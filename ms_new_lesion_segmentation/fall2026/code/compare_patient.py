"""
compare_patient.py - run every trained model on the SAME patient(s) and
put the results side by side (no training).

  --table           : no GPU. Per-patient test Dice of every model, from the
                      saved test results, to help pick a patient.
  --subjects A B .. : one figure per patient, one row per model.
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

RUNS = [  # (label, run folder, model type)
    ("2D baseline", "b100_baseline", "baseline"),
    ("2.5D U-Net", "b100_unet25d_v2", "unet25d"),
    ("2.5D Attention (ours)", "final_attn_drive", "attention"),
    ("Attention + cosine", "b100_attn_cos", "attention"),
]
CONN = ndimage.generate_binary_structure(3, 3)

ap = argparse.ArgumentParser()
ap.add_argument("--subjects", nargs="*", default=["00981157"])
ap.add_argument("--table", action="store_true")
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--runs_root", default="/content/drive/MyDrive/ms_runs")
ap.add_argument("--data_root", default="/content/local_1mm")
ap.add_argument("--out", default="/content/drive/MyDrive/ms_runs/compare")
args = ap.parse_args()
R = Path(args.runs_root)
runs = [r for r in RUNS if (R / r[1] / "best.pt").exists()]
print("models found:", ", ".join(r[0] for r in runs) or "none")


def table():
    cols, data = [], {}
    for label, run, _ in runs:
        f = R / run / f"test_thr{args.thr}.json"
        if not f.exists():
            continue
        cols.append(label)
        for r in json.load(open(f))["per_patient"]:
            data.setdefault(r["subject"], {})[label] = r[f"dice@{args.thr}"]
            data[r["subject"]]["gt"] = r["gt_voxels"]
    names = {"2D baseline": "Baseline", "2.5D U-Net": "2.5D", "2.5D Attention (ours)": "Attention",
             "Attention + cosine": "Attn+cosine"}
    short = [names[c] for c in cols]
    print(f"\n{'patient':<11}{'lesion vox':>11}" + "".join(f"{s:>14}" for s in short))
    for sub in sorted(data, key=lambda s: -data[s]["gt"]):
        row = data[sub]
        print(f"{sub:<11}{row['gt']:>11}" +
              "".join(f"{row.get(c, float('nan')):>14.3f}" for c in cols))
    print("\nTip: pick a patient where the models clearly differ.")


def lesion_counts(pred, gt):
    glab, ng = ndimage.label(gt, structure=CONN)
    plab, npred = ndimage.label(pred, structure=CONN)
    found = sum(1 for i in range(1, ng + 1) if pred[glab == i].any())
    fp = sum(1 for j in range(1, npred + 1) if not gt[plab == j].any())
    return found, ng, fp


def overlay(img, gt, pred):
    g = (img - img.min()) / (img.max() - img.min() + 1e-6)
    rgb = np.stack([g, g, g], -1)
    rgb[gt & ~pred] = [0, 1, 0]      # missed = green
    rgb[pred & ~gt] = [1, 0, 0]      # false alarm = red
    rgb[pred & gt] = [1, 1, 0]       # correct = yellow
    return rgb


def crop_box(mask2d, size, margin=25):
    ys, xs = np.where(mask2d)
    if len(ys) == 0:
        return slice(None), slice(None)
    cy, cx = int(ys.mean()), int(xs.mean())
    h = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + margin
    return (slice(max(cy - h, 0), min(cy + h, size[0])),
            slice(max(cx - h, 0), min(cx + h, size[1])))


def figure(sub, base, foll, gt, results):
    k = int(np.argmax(gt.sum(axis=(0, 1)))) if gt.any() else gt.shape[2] // 2
    b, f, g = base[..., k], foll[..., k], gt[..., k]
    cy, cx = crop_box(g, g.shape)
    rows = 1 + len(results)
    fig, ax = plt.subplots(rows, 4, figsize=(17, 4.2 * rows))
    top = [(b, "Baseline scan"), (f, "Follow-up scan"),
           (f - b, "Difference (model input)"), (g, "Ground truth")]
    for a, (img, t) in zip(ax[0], top):
        a.imshow(np.rot90(img), cmap="gray"); a.set_title(t); a.axis("off")
    for i, (label, prob, pred, d, found, ng, fp) in enumerate(results, 1):
        p = pred[..., k]
        panels = [(p, "Prediction", "gray"), (prob[..., k], "Probability", "magma")]
        for a, (img, t, cm) in zip(ax[i][:2], panels):
            a.imshow(np.rot90(img), cmap=cm, vmin=0, vmax=1); a.set_title(t); a.axis("off")
        ax[i][2].imshow(np.rot90(overlay(f, g, p)[cy, cx]))
        ax[i][2].set_title("Zoom: yellow=hit green=miss red=false alarm")
        ax[i][2].axis("off")
        ax[i][3].axis("off")
        ax[i][3].text(0, 0.5, f"{label}\n\n3D Dice: {d:.3f}\nLesions found: {found}/{ng}"
                      f"\nFalse alarms: {fp}\nPredicted {int(pred.sum())} vs "
                      f"true {int(gt.sum())} voxels", fontsize=14, va="center")
    fig.suptitle(f"Patient {sub} | slice {k} | threshold {args.thr}", fontsize=16)
    fig.tight_layout()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"compare_{sub}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / f"compare_{sub}.png")


def predict_all():
    import torch
    from train_new import build_model, load_patient, to_device, predict_probs
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    models = []
    for label, run, mtype in runs:
        m, _, n = build_model(mtype, dev)
        m.load_state_dict(torch.load(R / run / "best.pt", map_location=dev)["model"])
        models.append((label, m, n))
    for sub in args.subjects:
        d = Path(args.data_root) / sub
        base = np.load(d / "baseline.npy").astype(np.float32)
        foll = np.load(d / "followup.npy").astype(np.float32)
        s = to_device(load_patient(args.data_root, sub, 256), dev)
        gt = s["gt"].cpu().numpy()
        results = []
        print(f"\nPatient {sub}")
        for label, m, n in models:
            prob = predict_probs(m, s, n, 32, amp).cpu().numpy()
            pred = prob >= args.thr
            dsum = pred.sum() + gt.sum()
            dice = 1.0 if dsum == 0 else 2 * (pred & gt).sum() / dsum
            found, ng, fp = lesion_counts(pred, gt)
            print(f"  {label:<24} Dice {dice:.3f} | lesions found {found}/{ng}"
                  f" | false alarms {fp}")
            results.append((label, prob, pred, dice, found, ng, fp))
        figure(sub, base, foll, gt, results)
        del s


if args.table:
    table()
else:
    predict_all()
# END OF FILE
