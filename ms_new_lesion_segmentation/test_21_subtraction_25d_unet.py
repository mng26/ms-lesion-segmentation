import argparse
import json
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from openpyxl import Workbook


REGISTERED_ROOT = Path("/content/drive/MyDrive/ms_registered_data")

TEST_SUBJECTS = [
    "01668999", "01722254", "01888003", "01001835", "01003818",
    "01270947", "01296641", "01339318", "01344041", "01350625",
]


def get_registered_paths(sub):
    sub_dir = REGISTERED_ROOT / sub
    return {
        "t1": sub_dir / "t1_ref.nii.gz",
        "t2": sub_dir / "t2_registered_to_t1.nii.gz",
        "mask": sub_dir / "mask_on_t1_grid.nii.gz",
    }


def load_np(path):
    return nib.load(str(path)).get_fdata().astype(np.float32)


def zscore(x, eps=1e-6):
    return (x - float(x.mean())) / (float(x.std()) + eps)


def minmax01(x, eps=1e-8):
    x = x.astype(np.float32)
    return (x - float(x.min())) / (float(x.max()) - float(x.min()) + eps)


def compute_dice_np(pred_bin, gt_bin, eps=1e-6):
    pred = (pred_bin > 0.5).astype(np.float32)
    gt = (gt_bin > 0.5).astype(np.float32)

    inter = float((pred * gt).sum())
    denom = float(pred.sum() + gt.sum())

    return float((2.0 * inter + eps) / (denom + eps))


def load_subject(sub):
    paths = get_registered_paths(sub)

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} for {sub}: {path}\n"
                f"Make sure this test subject was included in preprocessing."
            )

    t1 = load_np(paths["t1"])
    t2 = load_np(paths["t2"])
    m = load_np(paths["mask"])

    if not (t1.shape == t2.shape == m.shape):
        raise ValueError(
            f"Shape mismatch after registration for {sub}: "
            f"t1={t1.shape}, t2={t2.shape}, mask={m.shape}"
        )

    return t1, t2, m


def make_diff_stack(t1, t2, k, n_slices=3):
    assert n_slices % 2 == 1

    half = n_slices // 2
    Z = t1.shape[-1]

    stack = []
    for dz in range(-half, half + 1):
        kk = min(max(k + dz, 0), Z - 1)

        t1s = zscore(t1[..., kk].astype(np.float32))
        t2s = zscore(t2[..., kk].astype(np.float32))
        diff = t2s - t1s

        stack.append(diff)

    return np.stack(stack, axis=0).astype(np.float32)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module):
    def __init__(self, in_ch=3, channels=(32, 64, 128, 256, 512)):
        super().__init__()

        c1, c2, c3, c4, c5 = channels

        self.enc1 = DoubleConv(in_ch, c1)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DoubleConv(c2, c3)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = DoubleConv(c3, c4)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(c4, c5)

        self.up4 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec4 = DoubleConv(c5 + c4, c4)

        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = DoubleConv(c4 + c3, c3)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = DoubleConv(c3 + c2, c2)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = DoubleConv(c2 + c1, c1)

        self.out = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        if d4.shape[-2:] != e4.shape[-2:]:
            d4 = F.interpolate(d4, size=e4.shape[-2:], mode="nearest")
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        if d3.shape[-2:] != e3.shape[-2:]:
            d3 = F.interpolate(d3, size=e3.shape[-2:], mode="nearest")
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="nearest")
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="nearest")
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out(d1)


@torch.no_grad()
def predict_volume_probs_25d(model, t1, t2, img_size, device, n_slices=3):
    model.eval()

    H, W, Z = t1.shape
    probs_vol = np.zeros((H, W, Z), dtype=np.float32)

    for k in range(Z):
        x_np = make_diff_stack(t1, t2, k, n_slices=n_slices)

        x = torch.from_numpy(x_np[None])  # (1, n_slices, H, W)

        x = F.interpolate(
            x,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        ).to(device)

        logits = model(x)
        probs = torch.sigmoid(logits)

        probs = F.interpolate(
            probs,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )

        probs_vol[..., k] = probs[0, 0].detach().cpu().numpy().astype(np.float32)

    return probs_vol


def choose_best_slice(gt, prob):
    gt_scores = [float(gt[..., k].sum()) for k in range(gt.shape[-1])]

    if max(gt_scores) > 0:
        return int(np.argmax(gt_scores))

    prob_scores = [float(prob[..., k].sum()) for k in range(prob.shape[-1])]
    return int(np.argmax(prob_scores))


def save_subject_visual(sub, t1, t2, gt_bin, pred_bin, prob, threshold, out_png, n_slices=3):
    k = choose_best_slice(gt_bin, prob)

    t1s = zscore(t1[..., k].astype(np.float32))
    t2s = zscore(t2[..., k].astype(np.float32))
    diff_center = t2s - t1s

    x_stack = make_diff_stack(t1, t2, k, n_slices=n_slices)

    fig, axes = plt.subplots(1, 6, figsize=(24, 4))

    axes[0].imshow(minmax01(t1s), cmap="gray")
    axes[0].set_title(f"{sub}\nT1 slice {k}")
    axes[0].axis("off")

    axes[1].imshow(minmax01(t2s), cmap="gray")
    axes[1].set_title("T2 registered")
    axes[1].axis("off")

    axes[2].imshow(minmax01(diff_center), cmap="gray")
    axes[2].set_title("Diff center")
    axes[2].axis("off")

    axes[3].imshow(gt_bin[..., k], cmap="gray")
    axes[3].set_title("Ground Truth")
    axes[3].axis("off")

    axes[4].imshow(pred_bin[..., k], cmap="gray")
    axes[4].set_title(f"Prediction thr={threshold:.2f}")
    axes[4].axis("off")

    im = axes[5].imshow(prob[..., k], cmap="gray")
    axes[5].set_title("Probability map")
    axes[5].axis("off")
    fig.colorbar(im, ax=axes[5], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Extra context image: diff(k-1), diff(k), diff(k+1)
    ctx_png = str(out_png).replace("_visual.png", "_context.png")

    fig, axes = plt.subplots(1, n_slices, figsize=(4 * n_slices, 4))
    if n_slices == 1:
        axes = [axes]

    half = n_slices // 2
    for i in range(n_slices):
        axes[i].imshow(minmax01(x_stack[i]), cmap="gray")
        axes[i].set_title(f"diff k{ i - half:+d}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(ctx_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_excel(subject_results, mean_dice, threshold, out_xlsx):
    wb = Workbook()

    ws = wb.active
    ws.title = "test_results"
    ws.append(["subject", "dice", "pred_voxels", "gt_voxels", "threshold", "visual_png"])

    for row in subject_results:
        ws.append([
            row["subject"],
            row["dice"],
            row["pred_voxels"],
            row["gt_voxels"],
            threshold,
            row["visual_png"],
        ])

    ws.append([])
    ws.append(["mean_dice", mean_dice])

    wb.save(out_xlsx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--run_name", type=str, default="test_registered_subtraction_25d")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--n_slices", type=int, default=3)

    args = parser.parse_args()

    assert args.n_slices % 2 == 1, "n_slices must be odd, e.g. 3 or 5"

    run_dir = Path("/content") / args.run_name
    vis_dir = run_dir / "test_visuals"

    run_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Run dir:", run_dir)
    print("Registered root:", REGISTERED_ROOT)
    print("Checkpoint:", args.ckpt_path)
    print(f"Input: 2.5D subtraction stack with {args.n_slices} slices")
    print("Threshold:", args.threshold)

    model = UNet2D(in_ch=args.n_slices).to(device)

    ckpt_path = Path(args.ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device)

    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.eval()

    subject_results = []
    dices = []

    for sub in TEST_SUBJECTS:
        print(f"\nSubject: {sub}")

        t1, t2, gt = load_subject(sub)

        prob = predict_volume_probs_25d(
            model=model,
            t1=t1,
            t2=t2,
            img_size=args.img_size,
            device=device,
            n_slices=args.n_slices,
        )

        pred = (prob >= args.threshold).astype(np.uint8)
        gt_bin = (gt > 0.5).astype(np.uint8)

        dice = compute_dice_np(pred, gt_bin)
        dices.append(dice)

        pred_voxels = int(pred.sum())
        gt_voxels = int(gt_bin.sum())

        out_png = vis_dir / f"{sub}_visual.png"

        save_subject_visual(
            sub=sub,
            t1=t1,
            t2=t2,
            gt_bin=gt_bin,
            pred_bin=pred,
            prob=prob,
            threshold=args.threshold,
            out_png=out_png,
            n_slices=args.n_slices,
        )

        subject_results.append({
            "subject": sub,
            "dice": float(dice),
            "pred_voxels": pred_voxels,
            "gt_voxels": gt_voxels,
            "visual_png": str(out_png),
        })

        print(
            f"{sub}: dice={dice:.4f} | "
            f"pred_voxels={pred_voxels} | "
            f"gt_voxels={gt_voxels}"
        )
        print(f"  saved png: {out_png}")

    mean_dice = float(np.mean(dices)) if len(dices) else 0.0

    thr_tag = str(args.threshold).replace(".", "p")

    json_path = run_dir / f"test_results_25d_thr_{thr_tag}.json"
    xlsx_path = run_dir / f"test_results_25d_thr_{thr_tag}.xlsx"

    summary = {
        "run_name": args.run_name,
        "checkpoint": str(ckpt_path),
        "input": f"2.5D_subtraction_{args.n_slices}_slices",
        "threshold": args.threshold,
        "mean_dice": mean_dice,
        "test_subjects": TEST_SUBJECTS,
        "subject_results": subject_results,
    }

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    save_excel(subject_results, mean_dice, args.threshold, xlsx_path)

    print("\nDone testing.")
    print(f"Mean Dice @ {args.threshold:.2f} = {mean_dice:.4f}")
    print("Saved JSON to:", json_path)
    print("Saved Excel to:", xlsx_path)
    print("Saved visuals in:", vis_dir)


if __name__ == "__main__":
    main()
