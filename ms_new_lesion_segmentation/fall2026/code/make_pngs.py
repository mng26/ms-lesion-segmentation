import argparse, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train_new import build_model, load_patient, to_device
from train_new import predict_probs, VAL_IDS, TEST_IDS

ap = argparse.ArgumentParser()
ap.add_argument("--run_name", required=True)
ap.add_argument("--split", default="test", choices=["val", "test"])
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--runs_root", default="/content/local_runs")
ap.add_argument("--val_root", default="/content/drive/MyDrive/ms_new_1mm")
ap.add_argument("--test_root", default="/content/local_1mm")
ap.add_argument("--img_size", type=int, default=256)
args = ap.parse_args()

run = Path(args.runs_root) / args.run_name
out = run / f"pngs_{args.split}"
out.mkdir(exist_ok=True)
root = Path(args.val_root if args.split == "val" else args.test_root)
ids = VAL_IDS if args.split == "val" else TEST_IDS
thr = args.thr


def overlay(img, gt, pred):
    g = (img - img.min()) / (img.max() - img.min() + 1e-6)
    rgb = np.stack([g, g, g], -1)
    rgb[gt & ~pred] = [0, 1, 0]       # missed lesion = green
    rgb[pred & ~gt] = [1, 0, 0]       # false positive = red
    rgb[pred & gt] = [1, 1, 0]        # correct = yellow
    return rgb


# ---- training curve
hist_path = run / "train_history.json"
if hist_path.exists():
    hist = json.load(open(hist_path))
    ep = [h["epoch"] for h in hist]
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(ep, [h["train_loss"] for h in hist], color="tab:gray")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    v = [(h["epoch"], h["val_dice"]) for h in hist
         if h["val_dice"] is not None]
    ax2.plot([a for a, _ in v], [b for _, b in v], color="tab:blue")
    ax2.set_ylabel("val Dice @0.5")
    ax1.set_title(f"{args.run_name}: train loss (gray), val Dice (blue)")
    fig.tight_layout()
    fig.savefig(run / "training_curve.png", dpi=150)
    plt.close(fig)
    print("saved training_curve.png")

# ---- one figure per patient
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _, n = build_model("attention", dev)
ck = torch.load(run / "best.pt", map_location=dev)
model.load_state_dict(ck["model"])
amp = dev.type == "cuda"

for sub in ids:
    s = to_device(load_patient(root, sub, args.img_size), dev)
    prob = predict_probs(model, s, n, 32, amp).cpu().numpy()
    gt = s["gt"].cpu().numpy()
    pred = prob >= thr
    if gt.any():
        k = int(np.argmax(gt.sum(axis=(0, 1))))
    else:
        k = int(np.argmax(prob.sum(axis=(0, 1))))
    base = np.load(root / sub / "baseline.npy")[..., k].astype(np.float32)
    foll = np.load(root / sub / "followup.npy")[..., k].astype(np.float32)
    dsum = pred.sum() + gt.sum()
    d = 2 * (pred & gt).sum() / max(dsum, 1)
    panels = [
        (base, "Baseline", "gray"),
        (foll, "Follow-up", "gray"),
        (foll - base, "Difference", "gray"),
        (gt[..., k], "Ground truth", "gray"),
        (pred[..., k], "Prediction", "gray"),
        (prob[..., k], "Probability", "magma"),
    ]
    fig, axes = plt.subplots(1, 7, figsize=(28, 4.4))
    for a, (img, title, cmap) in zip(axes, panels):
        im = a.imshow(np.rot90(img), cmap=cmap)
        a.set_title(title)
        a.axis("off")
    fig.colorbar(im, ax=axes[5], fraction=0.046)
    ov = overlay(foll, gt[..., k], pred[..., k])
    axes[6].imshow(np.rot90(ov))
    axes[6].set_title("Overlay: yellow=hit green=miss red=FP")
    axes[6].axis("off")
    ttl = f"{sub} | slice {k} | 3D Dice {d:.3f}"
    ttl += f" | pred {int(pred.sum())} vs gt {int(gt.sum())} voxels"
    fig.suptitle(ttl)
    fig.savefig(out / f"{sub}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", sub, f"Dice {d:.3f}", flush=True)
    del s

print("ALL DONE")
# END OF FILE
