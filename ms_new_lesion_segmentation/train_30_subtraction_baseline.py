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
        raise ValueError(f"Shape mismatch {sub}: t1={t1.shape}, t2={t2.shape}, m={m.shape}")

    return t1, t2, m


class RandomSliceDataset(Dataset):
    def __init__(self, subjects, n_samples=2400, img_size=256, lesion_slice_prob=0.9):
        self.subjects = subjects
        self.n_samples = n_samples
        self.img_size = img_size
        self.lesion_slice_prob = lesion_slice_prob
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
            print(f"  {sub}: shape={m.shape} | lesion_slices={len(lesion_idxs)} | total_slices={m.shape[-1]}")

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

        t1s = zscore(t1[..., k].astype(np.float32))
        t2s = zscore(t2[..., k].astype(np.float32))

        diff = t2s - t1s
        y2d = (m[..., k] > 0.5).astype(np.float32)

        x = torch.from_numpy(diff[None, ...])      # (1,H,W)
        y = torch.from_numpy(y2d[None, ...])       # (1,H,W)

        x = F.interpolate(x[None], size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)[0]
        y = F.interpolate(y[None], size=(self.img_size, self.img_size), mode="nearest")[0]

        return x, y


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False)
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
    def __init__(self, in_ch=1, channels=(32, 64, 128, 256, 512)):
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
def predict_volume_probs(model, t1, t2, img_size, device):
    model.eval()
    H, W, Z = t1.shape
    probs_vol = np.zeros((H, W, Z), dtype=np.float32)

    for k in range(Z):
        t1s = zscore(t1[..., k].astype(np.float32))
        t2s = zscore(t2[..., k].astype(np.float32))
        diff = t2s - t1s

        x = torch.from_numpy(diff[None, None, ...])  # (1,1,H,W)
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False).to(device)

        logits = model(x)
        probs = torch.sigmoid(logits)
        probs = F.interpolate(probs, size=(H, W), mode="bilinear", align_corners=False)

        probs_vol[..., k] = probs[0, 0].cpu().numpy().astype(np.float32)

    return probs_vol


@torch.no_grad()
def evaluate_val_3d(model, val_subjects, device, img_size=256, thr=0.5):
    rows = []
    dices = []

    for sub in val_subjects:
        t1, t2, gt = load_subject(sub)

        prob = predict_volume_probs(model, t1, t2, img_size, device)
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


def save_excel(history, config, out_xlsx):
    wb = Workbook()

    ws = wb.active
    ws.title = "history"
    ws.append(["epoch", "train_loss", "train_dice", "val_dice_3d"])
    for r in history:
        ws.append([r["epoch"], r["train_loss"], r["train_dice"], r["val_dice_3d"]])

    ws2 = wb.create_sheet("summary")
    ws2.append(["field", "value"])
    for k, v in config.items():
        if k != "best_val_subject_rows":
            ws2.append([k, str(v)])

    ws3 = wb.create_sheet("best_val_subjects")
    ws3.append(["subject", "dice_3d", "pred_voxels", "gt_voxels"])
    for r in config["best_val_subject_rows"]:
        ws3.append([r["subject"], r["dice_3d"], r["pred_voxels"], r["gt_voxels"]])

    wb.save(out_xlsx)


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
    args = parser.parse_args()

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
    print("Input: subtraction only = T2_registered - T1")
    print("Train subjects:", train_subjects)
    print("Val subjects:", val_subjects)

    train_ds = RandomSliceDataset(
        train_subjects,
        n_samples=args.n_samples,
        img_size=args.img_size,
        lesion_slice_prob=args.lesion_slice_prob,
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = UNet2D(in_ch=1).to(device)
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
            train_dices.append(dice_from_logits(logits.detach(), y.detach(), thr=args.thr_dice))

        train_loss = float(np.mean(losses))
        train_dice = float(np.mean(train_dices))

        val_dice, rows = evaluate_val_3d(
            model,
            val_subjects,
            device,
            img_size=args.img_size,
            thr=args.thr_dice,
        )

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
        "input": "subtraction_only_t2_minus_t1",
        "architecture": "2D_UNet",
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
