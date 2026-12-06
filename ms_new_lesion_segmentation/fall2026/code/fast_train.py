"""
fast_train.py  —  faster version of the 3 original training scripts.

SAME as the originals:  models (imported from the original files), loss,
train/val split, sampling rule (lesion_slice_prob), threshold, 3D Dice,
output format (best.pt works with the original test scripts).

WHAT IS FASTER:
  1. Difference images are computed ONCE per patient at the start
     (originals recompute z-score + subtraction for every single sample).
  2. All prepared data lives on the GPU -> no CPU data loader waiting.
  3. Validation patients are loaded ONCE (originals re-read them from
     Google Drive every epoch) and predicted 32 slices at a time
     (originals: 1 slice at a time).
  4. Mixed precision (AMP) on the GPU. Turn off with --no_amp.
  5. Optional: copy the data from Drive to Colab's local disk (--cache_dir),
     and load patients in parallel.

Usage (Colab):
  !python fast_train.py --model baseline  --run_name fast_baseline21
  !python fast_train.py --model unet25d   --run_name fast_unet25d21
  !python fast_train.py --model attention --run_name fast_attn21
"""
import argparse, importlib, json, random, shutil, time
T_START = time.time()
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# which original file each model comes from, its class name, and input channels
MODELS = {
    "baseline":  ("train_21_subtraction_baseline",       "UNet2D",          1),
    "unet25d":   ("train_21_subtraction_25d_unet",       "UNet2D",          3),
    "attention": ("train_21_subtraction_25d_attention",  "AttentionUNet2D", 3),
}


# ---------------------------------------------------------------- data prep
def diff_volume(t1, t2, eps=1e-6):
    """z-score every slice of both scans, then followup - baseline.
    Same math as the original zscore() applied slice by slice, but for all
    slices at once. Slices are on the last axis. Returns (H, W, Z)."""
    def z(v):
        v = v.astype(np.float64)
        m = v.mean(axis=(0, 1), keepdims=True)
        s = v.std(axis=(0, 1), keepdims=True)
        return (v - m) / (s + eps)
    return (z(t2) - z(t1)).astype(np.float32)


def prepare_subject(orig, sub, img_size):
    """Load one patient and turn it into ready-to-use tensors (on CPU)."""
    t1, t2, m = orig.load_subject(sub)          # original loader + shape check
    H, W, Z = m.shape

    d = torch.from_numpy(diff_volume(t1, t2)).permute(2, 0, 1)[:, None]   # (Z,1,H,W)
    d = F.interpolate(d, size=(img_size, img_size), mode="bilinear",
                      align_corners=False)[:, 0].contiguous()            # (Z,S,S)

    gt = m > 0.5                                                          # (H,W,Z) full size
    mk = torch.from_numpy(gt.astype(np.float32)).permute(2, 0, 1)[:, None]
    mk = F.interpolate(mk, size=(img_size, img_size), mode="nearest")[:, 0] > 0.5  # (Z,S,S)

    lesion = [k for k in range(Z) if gt[..., k].any()]
    if not lesion:                       # same fallback as the original
        lesion = list(range(Z))

    return {"sub": sub, "d": d, "m": mk, "gt": torch.from_numpy(gt),
            "lesion": lesion, "Z": Z, "H": H, "W": W}


def to_device(s, device):
    for key in ("d", "m", "gt"):
        s[key] = s[key].to(device)
    return s


def make_stack(d, ks, n_slices):
    """[diff(k-1), diff(k), diff(k+1)] for a batch of slice indices.
    Edges are clamped like the original. d: (Z,S,S), ks: (B,) -> (B,n,S,S)"""
    half = n_slices // 2
    offs = torch.arange(-half, half + 1, device=d.device)
    idx = (ks[:, None] + offs[None, :]).clamp(0, d.shape[0] - 1)
    return d[idx]


def sample_batch(train, batch_size, lsp, n_slices, device):
    """Same sampling rule as the original Dataset: random patient, then
    with probability lsp a lesion slice, otherwise any slice."""
    xs, ys = [], []
    for _ in range(batch_size):
        s = random.choice(train)
        k = random.choice(s["lesion"]) if random.random() < lsp else random.randrange(s["Z"])
        ks = torch.tensor([k], device=device)
        xs.append(make_stack(s["d"], ks, n_slices))
        ys.append(s["m"][k][None, None])
    return torch.cat(xs), torch.cat(ys).float()


# ---------------------------------------------------------------- validation
@torch.no_grad()
def predict_probs(model, s, n_slices, batch, use_amp):
    """Full-brain prediction, `batch` slices at a time. Returns (H,W,Z) probs."""
    model.eval()
    probs = torch.empty((s["H"], s["W"], s["Z"]), device=s["d"].device)
    for start in range(0, s["Z"], batch):
        ks = torch.arange(start, min(start + batch, s["Z"]), device=s["d"].device)
        x = make_stack(s["d"], ks, n_slices)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        p = torch.sigmoid(logits.float())
        p = F.interpolate(p, size=(s["H"], s["W"]), mode="bilinear", align_corners=False)[:, 0]
        probs[..., start:start + len(ks)] = p.permute(1, 2, 0)
    return probs


@torch.no_grad()
def evaluate(model, val, n_slices, thr, batch, use_amp, eps=1e-6):
    rows = []
    for s in val:
        pred = predict_probs(model, s, n_slices, batch, use_amp) >= thr
        gt = s["gt"]
        inter = (pred & gt).sum().item()
        p_sum, g_sum = pred.sum().item(), gt.sum().item()
        dice = (2 * inter + eps) / (p_sum + g_sum + eps)
        rows.append({"subject": s["sub"], "dice_3d": float(dice),
                     "pred_voxels": int(p_sum), "gt_voxels": int(g_sum)})
    return float(np.mean([r["dice_3d"] for r in rows])), rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--lesion_slice_prob", type=float, default=0.9)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--n_samples", type=int, default=2400)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--thr_dice", type=float, default=0.5)
    ap.add_argument("--bce_w", type=float, default=0.7)
    ap.add_argument("--dice_w", type=float, default=0.3)
    # speed options
    ap.add_argument("--no_amp", action="store_true", help="turn off mixed precision")
    ap.add_argument("--val_every", type=int, default=1)
    ap.add_argument("--val_batch", type=int, default=32)
    ap.add_argument("--load_threads", type=int, default=4)
    ap.add_argument("--data_root", default=None, help="override data folder")
    ap.add_argument("--cache_dir", default=None,
                    help="copy patient folders here first (e.g. /content/data_cache)")
    ap.add_argument("--runs_root", default="/content/runs")
    args = ap.parse_args()

    module_name, class_name, n_slices = MODELS[args.model]
    orig = importlib.import_module(module_name)        # original file
    ModelClass = getattr(orig, class_name)

    # ---- same seeding + same split as the original scripts
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    subjects = orig.ALL_SUBJECTS.copy()
    random.shuffle(subjects)
    n_val = max(3, int(round(len(subjects) * args.val_ratio)))
    val_subjects, train_subjects = subjects[:n_val], subjects[n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    run_dir = Path(args.runs_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- where the data comes from
    if args.data_root:
        orig.REGISTERED_ROOT = Path(args.data_root)
    if args.cache_dir:
        cache = Path(args.cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        t = time.time()
        for sub in subjects:
            if not (cache / sub).exists():
                shutil.copytree(orig.REGISTERED_ROOT / sub, cache / sub)
        orig.REGISTERED_ROOT = cache
        print(f"Data copied to local disk in {time.time() - t:.0f}s")

    print("Device:", device, "| AMP:", use_amp)
    print("Model:", args.model, f"({class_name}, {n_slices} input slice(s))")
    print("Data root:", orig.REGISTERED_ROOT)
    print("Train subjects:", train_subjects)
    print("Val subjects:", val_subjects)

    # ---- load + prepare every patient ONCE, in parallel, then move to GPU
    t = time.time()
    with ThreadPoolExecutor(args.load_threads) as pool:
        prep = list(pool.map(lambda s: prepare_subject(orig, s, args.img_size),
                             train_subjects + val_subjects))
    prep = [to_device(s, device) for s in prep]
    train, val = prep[:len(train_subjects)], prep[len(train_subjects):]
    for s in train:
        print(f"  {s['sub']}: Z={s['Z']} | lesion_slices={len(s['lesion'])}")
    print(f"Setup (loading data) took {time.time() - T_START:.0f}s "
          f"(patients: {time.time() - t:.0f}s)")

    # ---- same model, optimizer and loss as the originals
    model = ModelClass(in_ch=n_slices).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    steps = args.n_samples // args.batch_size

    best_val, best_rows, history = -1.0, [], []
    best_path = run_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = torch.zeros((), device=device)
        dice_sum = torch.zeros((), device=device)

        for _ in range(steps):
            x, y = sample_batch(train, args.batch_size, args.lesion_slice_prob, n_slices, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()                    # loss in full precision
            loss = args.bce_w * bce(logits, y) + args.dice_w * orig.soft_dice_loss(logits, y)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():                      # train dice @ thr, no GPU sync
                pred = (torch.sigmoid(logits) >= args.thr_dice).float()
                inter = (pred * y).sum(dim=(1, 2, 3))
                den = pred.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
                dice_sum += ((2 * inter + 1e-6) / (den + 1e-6)).mean()
                loss_sum += loss.detach()

        train_loss = (loss_sum / steps).item()
        train_dice = (dice_sum / steps).item()
        t_train = time.time() - t0

        t1 = time.time()
        do_val = epoch % args.val_every == 0 or epoch == 1 or epoch == args.epochs
        val_dice, rows = (evaluate(model, val, n_slices, args.thr_dice, args.val_batch, use_amp)
                          if do_val else (None, None))
        t_val = time.time() - t1

        vtxt = f"{val_dice:.4f}" if val_dice is not None else "  —   "
        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | "
              f"train_dice={train_dice:.4f} | val_dice_3d={vtxt} | "
              f"train {t_train:.0f}s | val {t_val:.0f}s")

        history.append({"epoch": epoch, "train_loss": train_loss, "train_dice": train_dice,
                        "val_dice_3d": val_dice, "train_sec": t_train, "val_sec": t_val})

        if val_dice is not None and val_dice > best_val:
            best_val, best_rows = val_dice, rows
            torch.save({"model": model.state_dict()}, str(best_path))
            print(f"Saved best model: {best_path}")

    config = {**vars(args), "class": class_name, "n_slices": n_slices,
              "train_subjects": train_subjects, "val_subjects": val_subjects,
              "best_val_dice_3d": best_val, "best_model_path": str(best_path),
              "best_val_subject_rows": best_rows,
              "total_min": (time.time() - T_START) / 60}
    with open(run_dir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nTraining done.")
    print(f"Total time: {(time.time() - T_START) / 60:.1f} min")
    print("Best 3D val dice:", best_val)
    print("Best model:", best_path)


if __name__ == "__main__":
    main()
