import argparse, importlib, json, math, random, time
T_START = time.time()
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from new_split import TRAIN_IDS, VAL_IDS, TEST_IDS

MODELS = {
    "baseline":  ("train_21_subtraction_baseline",       "UNet2D",          1),
    "unet25d":   ("train_21_subtraction_25d_unet",       "UNet2D",          3),
    "attention": ("train_21_subtraction_25d_attention",  "AttentionUNet2D", 3),
}
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


# ---------------------------------------------------------------- data
def diff_volume(t1, t2, eps=1e-6):
    """Per-slice z-score of both scans, then followup - baseline (same as original)."""
    def z(v):
        v = v.astype(np.float64)
        return (v - v.mean(axis=(0, 1), keepdims=True)) / (v.std(axis=(0, 1), keepdims=True) + eps)
    return (z(t2) - z(t1)).astype(np.float32)


def load_patient(root, sub, img_size):
    d = Path(root) / sub
    t1 = np.load(d / "baseline.npy").astype(np.float32)
    t2 = np.load(d / "followup.npy").astype(np.float32)
    gt = np.load(d / "mask.npy") > 0
    H, W, Z = gt.shape                                  # slices = last axis (like the old data)

    x = torch.from_numpy(diff_volume(t1, t2)).permute(2, 0, 1)[:, None]          # (Z,1,H,W)
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear",
                      align_corners=False)[:, 0].half().contiguous()             # (Z,S,S) fp16
    mk = torch.from_numpy(gt.astype(np.float32)).permute(2, 0, 1)[:, None]
    mk = F.interpolate(mk, size=(img_size, img_size), mode="nearest")[:, 0] > 0.5

    lesion = [k for k in range(Z) if gt[..., k].any()] or list(range(Z))
    return {"sub": sub, "d": x, "m": mk, "gt": torch.from_numpy(gt),
            "lesion": lesion, "Z": Z, "H": H, "W": W}


def to_device(s, device):
    for k in ("d", "m", "gt"):
        s[k] = s[k].to(device)
    return s


def load_many(root, ids, img_size, device, threads):
    with ThreadPoolExecutor(threads) as pool:
        loaded = pool.map(lambda i: load_patient(root, i, img_size), ids)
        return [to_device(s, device) for s in loaded]


def make_stack(d, ks, n_slices):
    half = n_slices // 2
    offs = torch.arange(-half, half + 1, device=d.device)
    idx = (ks[:, None] + offs[None, :]).clamp(0, d.shape[0] - 1)
    return d[idx].float()


def sample_batch(train, bs, lsp, n_slices, device):
    xs, ys = [], []
    for _ in range(bs):
        s = random.choice(train)
        k = random.choice(s["lesion"]) if random.random() < lsp else random.randrange(s["Z"])
        xs.append(make_stack(s["d"], torch.tensor([k], device=device), n_slices))
        ys.append(s["m"][k][None, None])
    return torch.cat(xs), torch.cat(ys).float()


# ---------------------------------------------------------------- model
def build_model(name, device):
    module, cls, n_slices = MODELS[name]
    orig = importlib.import_module(module)
    if hasattr(orig, "AttentionGate"):                  # gates in full precision
        fwd = orig.AttentionGate.forward
        def fp32_forward(self, g, x):
            with torch.autocast(device_type="cuda", enabled=False):
                return fwd(self, g.float(), x.float())
        orig.AttentionGate.forward = fp32_forward
    return getattr(orig, cls)(in_ch=n_slices).to(device), orig, n_slices


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict_probs(model, s, n_slices, batch, use_amp):
    model.eval()
    probs = torch.empty((s["H"], s["W"], s["Z"]), device=s["d"].device)
    for a in range(0, s["Z"], batch):
        ks = torch.arange(a, min(a + batch, s["Z"]), device=s["d"].device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(make_stack(s["d"], ks, n_slices))
        p = F.interpolate(torch.sigmoid(logits.float()), size=(s["H"], s["W"]),
                          mode="bilinear", align_corners=False)[:, 0]
        probs[..., a:a + len(ks)] = p.permute(1, 2, 0)
    return probs


def dice_at(probs, gt, thr, eps=1e-6):
    pred = probs >= thr
    inter = (pred & gt).sum().item()
    ps, gs = pred.sum().item(), gt.sum().item()
    return float((2 * inter + eps) / (ps + gs + eps)), int(ps), int(gs)


@torch.no_grad()
def evaluate(model, patients, n_slices, thrs, batch, use_amp):
    """Returns {thr: mean dice} and per-patient rows (for every threshold)."""
    rows = []
    for s in patients:
        probs = predict_probs(model, s, n_slices, batch, use_amp)
        row = {"subject": s["sub"]}
        for t in thrs:
            d, ps, gs = dice_at(probs, s["gt"], t)
            row[f"dice@{t}"], row[f"pred@{t}"], row["gt_voxels"] = d, ps, gs
        rows.append(row)
    means = {t: float(np.mean([r[f"dice@{t}"] for r in rows])) for t in thrs}
    return means, rows


# ---------------------------------------------------------------- test
def run_test(model, n_slices, args, run_dir, use_amp, device, root):
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model"])
    print(f"\nTEST | run={args.run_name} | thr={args.thr} | {len(TEST_IDS)} patients")
    rows = []
    for sub in TEST_IDS:                                 # one at a time (saves memory)
        s = to_device(load_patient(root, sub, args.img_size), device)
        _, r = evaluate(model, [s], n_slices, [args.thr], args.val_batch, use_amp)
        r = r[0]
        rows.append(r)
        print(f"  {sub}: dice={r[f'dice@{args.thr}']:.4f} | "
              f"pred={r[f'pred@{args.thr}']} | gt={r['gt_voxels']}")
        del s
    dices = [r[f"dice@{args.thr}"] for r in rows]
    out = {"run": args.run_name, "model": args.model, "sched": args.sched,
           "thr": args.thr, "mean_dice": float(np.mean(dices)),
           "std_dice": float(np.std(dices)), "median_dice": float(np.median(dices)),
           "per_patient": rows}
    json.dump(out, open(run_dir / f"test_thr{args.thr}.json", "w"), indent=2)
    print(f"\nRESULT {args.run_name} ({args.model}, sched={args.sched}): "
          f"TEST mean Dice @ {args.thr} = {out['mean_dice']:.4f} "
          f"(median {out['median_dice']:.4f})")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--model", default="attention", choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--lesion_slice_prob", type=float, default=0.9)
    ap.add_argument("--bce_w", type=float, default=0.7)
    ap.add_argument("--dice_w", type=float, default=0.3)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--n_samples", type=int, default=2400)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thr_dice", type=float, default=0.5)
    ap.add_argument("--val_every", type=int, default=1)
    ap.add_argument("--val_batch", type=int, default=32)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--data_root", default="/content/drive/MyDrive/ms_new_1mm")
    ap.add_argument("--runs_root", default="/content/runs")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sched", default="none", choices=["none", "cosine"])
    ap.add_argument("--cos_epochs", type=int, default=300)
    ap.add_argument("--test_root", default="")          # if set: test right after training
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    run_dir = Path(args.runs_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model, orig, n_slices = build_model(args.model, device)

    # ------------------------------------------------ TEST MODE
    if args.test:
        run_test(model, n_slices, args, run_dir, use_amp, device, args.data_root)
        return

    # ------------------------------------------------ TRAIN MODE
    print(f"Device: {device} | AMP: {use_amp} (attention gates fp32) | model: {args.model}")
    print(f"Settings: lsp={args.lesion_slice_prob} pos_weight={args.pos_weight} lr={args.lr} "
          f"bce/dice={args.bce_w}/{args.dice_w} epochs={args.epochs}")
    t = time.time()
    train = load_many(args.data_root, TRAIN_IDS, args.img_size, device, args.threads)
    val = load_many(args.data_root, VAL_IDS, args.img_size, device, args.threads)
    print(f"Loaded {len(train)} train + {len(val)} val patients in {time.time() - t:.0f}s "
          f"(shape {train[0]['H']}x{train[0]['W']}x{train[0]['Z']})")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sched = None
    if args.sched == "cosine":          # lr 1e-3 -> 1e-5 over cos_epochs, then stays at 1e-5
        lo = 1e-5 / args.lr
        T = args.cos_epochs
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(e, T) / T)))
    steps = args.n_samples // args.batch_size
    best_val, best_epoch, history = -1.0, 0, []
    start_epoch = 1
    last_path = run_dir / 'last.pt'
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scaler'])
        best_val, best_epoch = ck['best_val'], ck['best_epoch']
        history = ck['history']
        start_epoch = ck['epoch'] + 1
        if sched is not None and ck.get('sched'):
            sched.load_state_dict(ck['sched'])
        print(f'Resumed after epoch {ck["epoch"]} | best {best_val:.4f} @ epoch {best_epoch}')

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for _ in range(steps):
            x, y = sample_batch(train, args.batch_size, args.lesion_slice_prob, n_slices, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()
            loss = args.bce_w * bce(logits, y) + args.dice_w * orig.soft_dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach()
        train_loss = (loss_sum / steps).item()
        lr_now = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()
        t_train = time.time() - t0

        t1 = time.time()
        val_dice = None
        if epoch % args.val_every == 0 or epoch == 1 or epoch == args.epochs:
            means, _ = evaluate(model, val, n_slices, [args.thr_dice], args.val_batch, use_amp)
            val_dice = means[args.thr_dice]
        t_val = time.time() - t1

        vt = f"{val_dice:.4f}" if val_dice is not None else "  -   "
        print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | val_dice={vt} | "
              f"lr={lr_now:.1e} | train {t_train:.0f}s | val {t_val:.0f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_dice": val_dice,
                        "train_sec": t_train, "val_sec": t_val})
        if val_dice is not None and val_dice > best_val:
            best_val, best_epoch = val_dice, epoch
            torch.save({"model": model.state_dict()}, run_dir / "best.pt")
            print("  saved best", flush=True)
        stop = bool(args.patience) and epoch - best_epoch >= args.patience
        if epoch % 5 == 0 or stop or epoch == args.epochs:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                        'scaler': scaler.state_dict(), 'epoch': epoch,
                        'best_val': best_val, 'best_epoch': best_epoch,
                        'history': history,
                        'sched': sched.state_dict() if sched else None}, last_path)
            json.dump(history, open(run_dir / 'train_history.json', 'w'))
        if stop:
            print(f'Early stop: no gain for {args.patience} epochs (best epoch {best_epoch})')
            break

    # ------------------------------------------------ threshold sweep on VALIDATION (free)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model"])
    sweep, val_rows = evaluate(model, val, n_slices, THRESHOLDS, args.val_batch, use_amp)
    best_thr = max(sweep, key=sweep.get)
    print("\nValidation Dice by threshold (best model):")
    for t_, d in sweep.items():
        print(f"  thr {t_}: {d:.4f}" + ("   <- best" if t_ == best_thr else ""))

    summary = {**vars(args), "best_val_dice@0.5": best_val, "best_epoch": best_epoch,
               "val_by_threshold": sweep, "best_threshold": best_thr,
               "best_val_dice": sweep[best_thr], "val_per_patient": val_rows,
               "total_min": (time.time() - T_START) / 60}
    json.dump(history, open(run_dir / "train_history.json", "w"), indent=2)
    json.dump(summary, open(run_dir / "summary.json", "w"), indent=2)
    print(f"\nDone in {summary['total_min']:.1f} min | best epoch {best_epoch} | "
          f"best val Dice {sweep[best_thr]:.4f} @ thr {best_thr}")
    del train, val
    if args.test_root:
        run_test(model, n_slices, args, run_dir, use_amp, device, args.test_root)


if __name__ == "__main__":
    main()

# END OF FILE
