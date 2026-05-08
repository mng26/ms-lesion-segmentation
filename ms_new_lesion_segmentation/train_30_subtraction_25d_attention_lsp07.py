import argparse, json, random
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from openpyxl import Workbook


REGISTERED_ROOT = Path("/content/drive/MyDrive/ms_registered_data")

TRAIN_SUBJECTS = [
    "00516779",
    "00713519",
    "00749499",
    "00832617",
    "00890265",
    "00890509",
    "00907490",
    "00952337",
    "00960975",
    "00967329",
    "00981157",
    "01019493",
    "01036141",
    "01083481",
    "01135143",
    "01137872",
    "01138125",
    "01207768",
    "01227551",
    "01228144",
    "01228578",
    "01355333",
    "01356881",
    "01365320",
    "01383096",
    "01386182",
    "01390427",
    "01391956",
    "01397436",
    "01401875",
]

VAL_SUBJECTS = [
    "01581148_2",
    "01092669",
    "00967939",
    "01267851",
    "01581148_4",
]



# =========================
# HELPERS
# =========================

def load_np(path):
    return nib.load(str(path)).get_fdata().astype(np.float32)


def zscore(x, eps=1e-6):
    return (x - float(x.mean())) / (float(x.std()) + eps)


def dice_np(pred, gt, eps=1e-6):
    pred = (pred > 0.5).astype(np.float32)
    gt = (gt > 0.5).astype(np.float32)
    inter = float((pred * gt).sum())
    denom = float(pred.sum() + gt.sum())
    return float((2 * inter + eps) / (denom + eps))


def dice_from_logits(logits, y, thr=0.5, eps=1e-6):
    p = torch.sigmoid(logits)
    pred = (p >= thr).float()
    y = (y >= 0.5).float()

    inter = (pred * y).sum(dim=(1, 2, 3))
    denom = pred.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))

    return float(((2 * inter + eps) / (denom + eps)).mean().item())


def soft_dice_loss(logits, y, eps=1e-6):
    p = torch.sigmoid(logits)
    y = (y >= 0.5).float()

    inter = (p * y).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))

    return 1.0 - ((2 * inter + eps) / (denom + eps)).mean()


def paths_for(sub):
    d = REGISTERED_ROOT / sub
    return {
        "t1": d / "t1_ref.nii.gz",
        "t2": d / "t2_registered_to_t1.nii.gz",
        "mask": d / "mask_on_t1_grid.nii.gz",
    }


def load_subject(sub):
    p = paths_for(sub)

    for name, path in p.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} for {sub}: {path}")

    t1 = load_np(p["t1"])
    t2 = load_np(p["t2"])
    m = load_np(p["mask"])

    if not (t1.shape == t2.shape == m.shape):
        raise ValueError(
            f"Shape mismatch {sub}: "
            f"t1={t1.shape}, t2={t2.shape}, mask={m.shape}"
        )

    return t1, t2, m


def make_diff_stack(t1, t2, k, n_slices=3):
    """
    Returns:
        [diff(k-1), diff(k), diff(k+1)]
    Shape:
        (n_slices, H, W)
    """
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


# =========================
# DATASET
# =========================

class RandomSliceDataset25D(Dataset):
    def __init__(
        self,
        subjects,
        n_samples=2400,
        img_size=256,
        lesion_slice_prob=0.9,
        n_slices=3,
    ):
        self.subjects = subjects
        self.n_samples = n_samples
        self.img_size = img_size
        self.lesion_slice_prob = lesion_slice_prob
        self.n_slices = n_slices

        self.vols = {}
        self.lesion_slices = {}

        print("Loading train subjects...")

        for sub in subjects:
            t1, t2, m = load_subject(sub)
            self.vols[sub] = (t1, t2, m)

            lesion_idxs = [k for k in range(m.shape[-1]) if np.any(m[..., k] > 0.5)]

            if len(lesion_idxs) == 0:
                lesion_idxs = list(range(m.shape[-1]))

            self.lesion_slices[sub] = lesion_idxs

            print(
                f"  {sub}: shape={m.shape} | "
                f"lesion_slices={len(lesion_idxs)} | "
                f"total_slices={m.shape[-1]}"
            )

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        sub = random.choice(self.subjects)

        t1, t2, m = self.vols[sub]
        z = m.shape[-1]

        if random.random() < self.lesion_slice_prob:
            k = random.choice(self.lesion_slices[sub])
        else:
            k = random.randrange(z)

        x_np = make_diff_stack(t1, t2, k, n_slices=self.n_slices)
        y_np = (m[..., k] > 0.5).astype(np.float32)[None, ...]

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)

        x = F.interpolate(
            x[None],
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )[0]

        y = F.interpolate(
            y[None],
            size=(self.img_size, self.img_size),
            mode="nearest",
        )[0]

        return x, y


# =========================
# ATTENTION U-NET MODEL
# =========================

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3):
        super().__init__()

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=k,
            padding=k // 2,
            bias=False,
        )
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


class AttentionGate(nn.Module):
    def __init__(self, g_ch, x_ch, mid_ch):
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(g_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(x_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(mid_ch, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g_proj = self.W_g(g)

        if g_proj.shape[-2:] != x.shape[-2:]:
            g_proj = F.interpolate(
                g_proj,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x_proj = self.W_x(x)

        att = self.psi(self.relu(g_proj + x_proj))

        return x * att


class AttentionUNet2D(nn.Module):
    def __init__(self, in_ch=3, channels=(32, 64, 128, 256, 512)):
        super().__init__()

        c1, c2, c3, c4, c5 = channels

        # Encoder
        self.enc1 = DoubleConv(in_ch, c1)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DoubleConv(c2, c3)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = DoubleConv(c3, c4)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(c4, c5)

        # Upsampling
        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # Attention gates
        self.att4 = AttentionGate(g_ch=c5, x_ch=c4, mid_ch=c4 // 2)
        self.att3 = AttentionGate(g_ch=c4, x_ch=c3, mid_ch=c3 // 2)
        self.att2 = AttentionGate(g_ch=c3, x_ch=c2, mid_ch=c2 // 2)
        self.att1 = AttentionGate(g_ch=c2, x_ch=c1, mid_ch=c1 // 2)

        # Decoder
        self.dec4 = DoubleConv(c5 + c4, c4)
        self.dec3 = DoubleConv(c4 + c3, c3)
        self.dec2 = DoubleConv(c3 + c2, c2)
        self.dec1 = DoubleConv(c2 + c1, c1)

        self.out = nn.Conv2d(c1, 1, kernel_size=1)

    def _cat(self, up, skip):
        if up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(
                up,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        return torch.cat([up, skip], dim=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # Bottleneck
        b = self.bottleneck(self.pool4(e4))

        # Decoder with attention-gated skips
        up4 = self.up4(b)
        e4_att = self.att4(g=up4, x=e4)
        d4 = self.dec4(self._cat(up4, e4_att))

        up3 = self.up3(d4)
        e3_att = self.att3(g=up3, x=e3)
        d3 = self.dec3(self._cat(up3, e3_att))

        up2 = self.up2(d3)
        e2_att = self.att2(g=up2, x=e2)
        d2 = self.dec2(self._cat(up2, e2_att))

        up1 = self.up1(d2)
        e1_att = self.att1(g=up1, x=e1)
        d1 = self.dec1(self._cat(up1, e1_att))

        return self.out(d1)


# =========================
# 3D VALIDATION
# =========================

@torch.no_grad()
def predict_volume_probs_25d_attention(model, t1, t2, img_size, device, n_slices=3):
    model.eval()

    H, W, Z = t1.shape
    probs_vol = np.zeros((H, W, Z), dtype=np.float32)

    for k in range(Z):
        x_np = make_diff_stack(t1, t2, k, n_slices=n_slices)

        x = torch.from_numpy(x_np[None])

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


@torch.no_grad()
def evaluate_val_3d(model, val_subjects, device, img_size=256, thr=0.5, n_slices=3):
    rows = []
    dices = []

    for sub in val_subjects:
        t1, t2, gt = load_subject(sub)

        prob = predict_volume_probs_25d_attention(
            model=model,
            t1=t1,
            t2=t2,
            img_size=img_size,
            device=device,
            n_slices=n_slices,
        )

        pred = (prob >= thr).astype(np.uint8)
        gt_bin = (gt > 0.5).astype(np.uint8)

        dice = dice_np(pred, gt_bin)
        dices.append(dice)

        rows.append({
            "subject": sub,
            "dice_3d": float(dice),
            "pred_voxels": int(pred.sum()),
            "gt_voxels": int(gt_bin.sum()),
        })

    return float(np.mean(dices)), rows


# =========================
# SAVE
# =========================

def save_excel(history, config, out_xlsx):
    wb = Workbook()

    ws = wb.active
    ws.title = "history"
    ws.append(["epoch", "train_loss", "train_dice", "val_dice_3d"])

    for r in history:
        ws.append([
            r["epoch"],
            r["train_loss"],
            r["train_dice"],
            r["val_dice_3d"],
        ])

    ws2 = wb.create_sheet("summary")
    ws2.append(["field", "value"])

    for k, v in config.items():
        if k != "best_val_subject_rows":
            ws2.append([k, str(v)])

    ws3 = wb.create_sheet("best_val_subjects")
    ws3.append(["subject", "dice_3d", "pred_voxels", "gt_voxels"])

    for r in config["best_val_subject_rows"]:
        ws3.append([
            r["subject"],
            r["dice_3d"],
            r["pred_voxels"],
            r["gt_voxels"],
        ])

    wb.save(out_xlsx)


# =========================
# MAIN
# =========================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_name", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos_weight", type=float, default=10.0)
    parser.add_argument("--lesion_slice_prob", type=float, default=0.9)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--n_samples", type=int, default=2400)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--thr_dice", type=float, default=0.5)
    parser.add_argument("--bce_w", type=float, default=0.7)
    parser.add_argument("--dice_w", type=float, default=0.3)
    parser.add_argument("--n_slices", type=int, default=3)
    parser.add_argument("--val_every", type=int, default=5)

    args = parser.parse_args()

    assert args.n_slices % 2 == 1, "n_slices must be odd, e.g. 3 or 5"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_dir = Path("/content/runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_subjects = TRAIN_SUBJECTS
    val_subjects = VAL_SUBJECTS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Run dir:", run_dir)
    print("Registered root:", REGISTERED_ROOT)
    print(f"Input: 2.5D subtraction stack with {args.n_slices} slices")
    print("Architecture: Attention U-Net")
    print("Channels:", args.n_slices)
    print("Train subjects:", train_subjects)
    print("Val subjects:", val_subjects)

    train_ds = RandomSliceDataset25D(
        train_subjects,
        n_samples=args.n_samples,
        img_size=args.img_size,
        lesion_slice_prob=args.lesion_slice_prob,
        n_slices=args.n_slices,
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = AttentionUNet2D(in_ch=args.n_slices).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([args.pos_weight], dtype=torch.float32, device=device)
    )

    best_val = -1.0
    best_path = run_dir / "best.pt"
    best_rows = []
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        losses = []
        train_dices = []

        for x, y in train_dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)

            loss_bce = bce(logits, y)
            loss_dice = soft_dice_loss(logits, y)

            loss = args.bce_w * loss_bce + args.dice_w * loss_dice

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(float(loss.item()))
            train_dices.append(
                dice_from_logits(
                    logits.detach(),
                    y.detach(),
                    thr=args.thr_dice,
                )
            )

        train_loss = float(np.mean(losses))
        train_dice = float(np.mean(train_dices))

        if epoch % args.val_every == 0 or epoch == 1 or epoch == args.epochs:
            val_dice, rows = evaluate_val_3d(
                model=model,
                val_subjects=val_subjects,
                device=device,
                img_size=args.img_size,
                thr=args.thr_dice,
                n_slices=args.n_slices,
            )
        else:
            val_dice = -1.0
            rows = []

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"train_dice={train_dice:.4f} | "
            f"val_dice_3d={val_dice:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_dice": train_dice,
            "val_dice_3d": val_dice,
        })

        if val_dice > best_val:
            best_val = val_dice
            best_rows = rows
            torch.save({"model": model.state_dict()}, str(best_path))
            print(f"Saved best model: {best_path}")

    config = {
        "run_name": args.run_name,
        "input": f"2.5D_subtraction_{args.n_slices}_slices",
        "architecture": "Attention_UNet_2D_with_2.5D_input",
        "n_slices": args.n_slices,
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "best_val_dice_3d": best_val,
        "best_model_path": str(best_path),
        "best_val_subject_rows": best_rows,
    }

    with open(run_dir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)

    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    save_excel(history, config, run_dir / "train_results.xlsx")

    print("\nTraining done.")
    print("Best 3D val dice:", best_val)
    print("Best model:", best_path)


if __name__ == "__main__":
    main()
