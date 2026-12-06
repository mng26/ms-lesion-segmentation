"""
exp_old.py - quick attention experiments on the OLD split
(21 train / 5 val / 10 test, ms_registered_data). One command =
train 100 epochs -> pick best epoch on val -> test once at thr 0.5.

  --att   gate | scse | cbam   (gate = current Attention U-Net)
  --sched none | cosine        (cosine = learning rate slowly lowered)
"""
import argparse, importlib, json, random, shutil, time
T0 = time.time()
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TEST_IDS = ["01668999", "01722254", "01888003", "01001835", "01003818",
            "01270947", "01296641", "01339318", "01344041", "01350625"]


# ------------------------------------------------ extra attention blocks
class SCSE(nn.Module):
    """Channel squeeze-excitation + spatial squeeze-excitation."""
    def __init__(self, ch, r=8):
        super().__init__()
        mid = max(ch // r, 4)
        self.cse = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1), nn.Sigmoid())
        self.sse = nn.Sequential(nn.Conv2d(ch, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


class CBAM(nn.Module):
    """Channel attention (avg + max) then spatial attention (7x7)."""
    def __init__(self, ch, r=8):
        super().__init__()
        mid = max(ch // r, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        a = self.mlp(F.adaptive_avg_pool2d(x, 1))
        m = self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(a + m)
        s = torch.cat([x.mean(1, keepdim=True),
                       x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.spatial(s))


def build_model(att, device):
    orig = importlib.import_module("train_21_subtraction_25d_attention")
    gate_fwd = orig.AttentionGate.forward

    def gate_fp32(self, g, x):
        with torch.autocast(device_type="cuda", enabled=False):
            return gate_fwd(self, g.float(), x.float())
    orig.AttentionGate.forward = gate_fp32

    if att in ("scse", "cbam"):
        Block = SCSE if att == "scse" else CBAM
        Base = orig.DoubleConv

        class DoubleConvAtt(Base):
            def __init__(self, in_ch, out_ch):
                super().__init__(in_ch, out_ch)
                self.att = Block(out_ch)

            def forward(self, x):
                return self.att(super().forward(x))
        orig.DoubleConv = DoubleConvAtt
    model = orig.AttentionUNet2D(in_ch=3).to(device)
    return model, orig


# ------------------------------------------------ data
def diff_volume(t1, t2, eps=1e-6):
    def z(v):
        v = v.astype(np.float64)
        m = v.mean(axis=(0, 1), keepdims=True)
        s = v.std(axis=(0, 1), keepdims=True)
        return (v - m) / (s + eps)
    return (z(t2) - z(t1)).astype(np.float32)


def prepare(orig, sub, size, device):
    t1, t2, m = orig.load_subject(sub)
    H, W, Z = m.shape
    d = torch.from_numpy(diff_volume(t1, t2)).permute(2, 0, 1)[:, None]
    d = F.interpolate(d, size=(size, size), mode="bilinear",
                      align_corners=False)[:, 0].contiguous()
    gt = m > 0.5
    mk = torch.from_numpy(gt.astype(np.float32)).permute(2, 0, 1)[:, None]
    mk = F.interpolate(mk, size=(size, size), mode="nearest")[:, 0] > 0.5
    lesion = [k for k in range(Z) if gt[..., k].any()] or list(range(Z))
    s = {"sub": sub, "d": d, "m": mk, "gt": torch.from_numpy(gt),
         "lesion": lesion, "Z": Z, "H": H, "W": W}
    for k in ("d", "m", "gt"):
        s[k] = s[k].to(device)
    return s


def stack(d, ks):
    offs = torch.arange(-1, 2, device=d.device)
    idx = (ks[:, None] + offs[None, :]).clamp(0, d.shape[0] - 1)
    return d[idx]


def batch(train, bs, lsp, device):
    xs, ys = [], []
    for _ in range(bs):
        s = random.choice(train)
        if random.random() < lsp:
            k = random.choice(s["lesion"])
        else:
            k = random.randrange(s["Z"])
        xs.append(stack(s["d"], torch.tensor([k], device=device)))
        ys.append(s["m"][k][None, None])
    return torch.cat(xs), torch.cat(ys).float()


@torch.no_grad()
def dice_3d(model, s, thr, amp, eps=1e-6):
    model.eval()
    probs = torch.empty((s["H"], s["W"], s["Z"]), device=s["d"].device)
    for a in range(0, s["Z"], 32):
        ks = torch.arange(a, min(a + 32, s["Z"]), device=s["d"].device)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=amp):
            lg = model(stack(s["d"], ks))
        p = F.interpolate(torch.sigmoid(lg.float()), size=(s["H"], s["W"]),
                          mode="bilinear", align_corners=False)[:, 0]
        probs[..., a:a + len(ks)] = p.permute(1, 2, 0)
    pred, gt = probs >= thr, s["gt"]
    inter = (pred & gt).sum().item()
    ps, gs = pred.sum().item(), gt.sum().item()
    return float((2 * inter + eps) / (ps + gs + eps)), int(ps), int(gs)


# ------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--att", default="gate", choices=["gate", "scse", "cbam"])
    ap.add_argument("--sched", default="none", choices=["none", "cosine"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--lesion_slice_prob", type=float, default=0.9)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_root",
                    default="/content/drive/MyDrive/ms_registered_data")
    ap.add_argument("--cache_dir", default="/content/data_cache")
    ap.add_argument("--runs_root", default="/content/drive/MyDrive/ms_runs")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    run = Path(args.runs_root) / args.run_name
    run.mkdir(parents=True, exist_ok=True)

    model, orig = build_model(args.att, dev)
    subs = orig.ALL_SUBJECTS.copy()
    random.shuffle(subs)                       # same split as the paper
    val_ids, train_ids = subs[:5], subs[5:]

    src = Path(args.data_root)
    if args.cache_dir:                         # copy to local disk once
        cache = Path(args.cache_dir)
        for sub in train_ids + val_ids + TEST_IDS:
            if not (cache / sub).exists():
                shutil.copytree(src / sub, cache / sub)
        src = cache
    orig.REGISTERED_ROOT = src

    print(f"att={args.att} sched={args.sched} lsp={args.lesion_slice_prob} "
          f"epochs={args.epochs} | params="
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    with ThreadPoolExecutor(4) as pool:
        train = list(pool.map(lambda s: prepare(orig, s, 256, dev), train_ids))
        val = list(pool.map(lambda s: prepare(orig, s, 256, dev), val_ids))
    print(f"loaded {len(train)} train + {len(val)} val "
          f"in {time.time() - T0:.0f}s")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = None
    if args.sched == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=1e-5)
    pw = torch.tensor([args.pos_weight], device=dev)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_ep, hist = -1.0, 0, []

    for ep in range(1, args.epochs + 1):
        t = time.time()
        model.train()
        tot = torch.zeros((), device=dev)
        for _ in range(300):                   # 2400 slices / batch 8
            x, y = batch(train, 8, args.lesion_slice_prob, dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=amp):
                lg = model(x)
            lg = lg.float()
            loss = 0.7 * bce(lg, y) + 0.3 * orig.soft_dice_loss(lg, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.detach()
        if sched:
            sched.step()
        v = float(np.mean([dice_3d(model, s, args.thr, amp)[0] for s in val]))
        lr = opt.param_groups[0]["lr"]
        print(f"Epoch {ep}/{args.epochs} | loss={(tot / 300).item():.4f} | "
              f"val={v:.4f} | lr={lr:.1e} | {time.time() - t:.0f}s",
              flush=True)
        hist.append({"epoch": ep, "loss": (tot / 300).item(), "val": v})
        if v > best:
            best, best_ep = v, ep
            torch.save({"model": model.state_dict()}, run / "best.pt")
            print("  saved best", flush=True)

    json.dump(hist, open(run / "train_history.json", "w"))
    del train, val

    # ---- test once with the best epoch
    ck = torch.load(run / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    rows = []
    for sub in TEST_IDS:
        s = prepare(orig, sub, 256, dev)
        d, ps, gs = dice_3d(model, s, args.thr, amp)
        rows.append({"subject": sub, "dice": d, "pred": ps, "gt": gs})
        print(f"  {sub}: dice={d:.4f} | pred={ps} | gt={gs}")
        del s
    dices = [r["dice"] for r in rows]
    out = {**vars(args), "best_val": best, "best_epoch": best_ep,
           "test_mean": float(np.mean(dices)),
           "test_median": float(np.median(dices)), "per_patient": rows,
           "minutes": (time.time() - T0) / 60}
    json.dump(out, open(run / "result.json", "w"), indent=2)
    print(f"\nRESULT {args.run_name}: best val {best:.4f} @ epoch {best_ep}"
          f" | TEST mean {out['test_mean']:.4f} "
          f"median {out['test_median']:.4f} | {out['minutes']:.0f} min")


if __name__ == "__main__":
    main()

# END OF FILE
