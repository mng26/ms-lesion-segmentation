"""
convert_new_data.py — run ONCE. Converts the supervisor's 0.5 mm data to 1 mm .npy files.

For each patient it reads the 3 files of one set, averages every 2x2x2 block
(0.5 mm -> 1 mm), and saves:
    baseline.npy  (float16)   followup.npy (float16)   mask.npy (uint8, 0/1)

Usage:
  !python convert_new_data.py --group trainval      (the 60 train+val patients, needed for tuning)
  !python convert_new_data.py --group test          (the 40 test patients, needed only at the end)
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

from new_split import TRAIN_IDS, VAL_IDS, TEST_IDS

SETS = {
    # padded set: follow-up registered onto baseline, every patient padded to the same size
    "padded":   ("baseline_0p5_norm_padded.nii.gz",
                 "followup_registered_0p5_norm_padded.nii.gz",
                 "label_0p5_padded.nii.gz"),
    # follow-up-space set: baseline registered onto follow-up
    "followup": ("baseline_0p5_registered_to_followup_norm.nii.gz",
                 "followup_0p5_norm.nii.gz",
                 "label_0p5_in_followup_space.nii.gz"),
}


def convert(pid, src_root, dst_root, files):
    out = dst_root / pid
    if (out / "mask.npy").exists():
        return f"{pid}: already done, skipped"
    t = time.time()
    vols = [nib.load(str(src_root / pid / f)).get_fdata(dtype=np.float32) for f in files]
    if not (vols[0].shape == vols[1].shape == vols[2].shape):
        return f"{pid}: ❌ SHAPE MISMATCH {[v.shape for v in vols]} — skipped"

    # crop to even size, then average each 2x2x2 block
    D, H, W = (s - s % 2 for s in vols[0].shape)
    x = torch.from_numpy(np.stack([v[:D, :H, :W] for v in vols]))[None]   # (1,3,D,H,W)
    del vols
    x = F.avg_pool3d(x, 2)[0]                                             # (3,D/2,H/2,W/2)

    base, follow, mavg = x[0], x[1], x[2]
    mask = (mavg >= 0.5)
    lesion_05 = float(mavg.sum()) * 8          # how many 0.5 mm label voxels there were
    lesion_1 = int(mask.sum())

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "baseline.npy", base.half().numpy())
    np.save(out / "followup.npy", follow.half().numpy())
    np.save(out / "mask.npy", mask.numpy().astype(np.uint8))   # saved last = "done" marker
    return (f"{pid}: {tuple(x.shape[1:])} | lesion voxels 0.5mm={lesion_05:.0f} "
            f"-> 1mm={lesion_1} (expected ~{lesion_05 / 8:.0f}) | {time.time() - t:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["trainval", "test", "all"])
    ap.add_argument("--set", default="padded", choices=list(SETS))
    ap.add_argument("--src", default="/content/drive/MyDrive/ms_preprocessed")
    ap.add_argument("--dst", default="/content/drive/MyDrive/ms_new_1mm")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    ids = {"trainval": TRAIN_IDS + VAL_IDS, "test": TEST_IDS,
           "all": TRAIN_IDS + VAL_IDS + TEST_IDS}[args.group]
    src, dst = Path(args.src), Path(args.dst)
    files = SETS[args.set]
    print(f"Converting {len(ids)} patients | set={args.set} | {src} -> {dst}")

    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        for i, msg in enumerate(pool.map(lambda p: convert(p, src, dst, files), ids), 1):
            print(f"[{i}/{len(ids)}] {msg}", flush=True)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
