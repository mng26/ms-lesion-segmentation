"""
eval_lesions.py - deeper evaluation of a trained model (no training).
  * lesion-wise detection: how many lesions found / missed / false alarms
  * detection rate by lesion size
  * post-processing: remove predicted blobs smaller than N voxels,
    N chosen on VALIDATION, then applied once to TEST
Runs on GPU or CPU (CPU ~45 min).
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from train_new import build_model, load_patient, to_device
from train_new import predict_probs, VAL_IDS, TEST_IDS

ap = argparse.ArgumentParser()
ap.add_argument("--run_name", default="final_attn_drive")
ap.add_argument("--runs_root", default="/content/drive/MyDrive/ms_runs")
ap.add_argument("--val_root", default="/content/drive/MyDrive/ms_new_1mm")
ap.add_argument("--test_root", default="/content/local_1mm")
ap.add_argument("--thr", type=float, default=0.5)
args = ap.parse_args()

MIN_SIZES = [0, 3, 5, 10, 20, 50]
SIZE_BINS = [(1, 10), (10, 50), (50, 200), (200, 10 ** 9)]
CONN = ndimage.generate_binary_structure(3, 3)   # 26-connectivity
run = Path(args.runs_root) / args.run_name
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = dev.type == "cuda"
model, _, n = build_model("attention", dev)
ck = torch.load(run / "best.pt", map_location=dev)
model.load_state_dict(ck["model"])


def remove_small(pred, min_size):
    if min_size == 0:
        return pred
    lab, k = ndimage.label(pred, structure=CONN)
    if k == 0:
        return pred
    sizes = ndimage.sum(pred, lab, range(1, k + 1))
    keep = np.where(sizes >= min_size)[0] + 1
    return np.isin(lab, keep)


def lesion_stats(pred, gt):
    """Per-lesion counts. A true lesion is 'found' if any predicted voxel
    touches it; a predicted blob is a false alarm if it touches no lesion."""
    glab, ng = ndimage.label(gt, structure=CONN)
    plab, npred = ndimage.label(pred, structure=CONN)
    found_sizes, missed_sizes = [], []
    for i in range(1, ng + 1):
        m = glab == i
        (found_sizes if pred[m].any() else missed_sizes).append(int(m.sum()))
    fp = sum(1 for j in range(1, npred + 1) if not gt[plab == j].any())
    return {"n_gt": ng, "n_pred": npred, "found": len(found_sizes),
            "fp": fp, "found_sizes": found_sizes,
            "missed_sizes": missed_sizes}


def dice(pred, gt):
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else float(2 * (pred & gt).sum() / s)


def evaluate(ids, root):
    rows = []
    for sub in ids:
        s = to_device(load_patient(root, sub, 256), dev)
        prob = predict_probs(model, s, n, 32, amp).cpu().numpy()
        gt = s["gt"].cpu().numpy()
        del s
        base = prob >= args.thr
        r = {"subject": sub, "gt_voxels": int(gt.sum())}
        for ms in MIN_SIZES:
            p = remove_small(base, ms)
            r[f"dice_cc{ms}"] = dice(p, gt)
            r[f"les_cc{ms}"] = lesion_stats(p, gt)
        rows.append(r)
        print(f"  {sub}: dice={r['dice_cc0']:.3f} | lesions found "
              f"{r['les_cc0']['found']}/{r['les_cc0']['n_gt']} | "
              f"false alarms {r['les_cc0']['fp']}", flush=True)
    return rows


def summary(rows, ms):
    L = [r[f"les_cc{ms}"] for r in rows]
    ngt = sum(x["n_gt"] for x in L)
    found = sum(x["found"] for x in L)
    npred = sum(x["n_pred"] for x in L)
    fp = sum(x["fp"] for x in L)
    sens = found / ngt if ngt else 0.0
    prec = (npred - fp) / npred if npred else 0.0
    f1 = 2 * sens * prec / (sens + prec) if sens + prec else 0.0
    d = [r[f"dice_cc{ms}"] for r in rows]
    out = {"min_size": ms, "dice_mean": float(np.mean(d)),
           "dice_median": float(np.median(d)), "lesions_gt": ngt,
           "lesions_found": found, "false_alarms": fp,
           "sensitivity": sens, "precision": prec, "lesion_f1": f1}
    fs = [s for x in L for s in x["found_sizes"]]
    mss = [s for x in L for s in x["missed_sizes"]]
    for lo, hi in SIZE_BINS:
        f = sum(lo <= s < hi for s in fs)
        m = sum(lo <= s < hi for s in mss)
        key = f"detect_{lo}-{hi if hi < 10 ** 9 else 'inf'}vox"
        out[key] = f"{f}/{f + m}"
    return out


def table(title, rows):
    print(f"\n{title}")
    print(f"{'min blob':>9}{'Dice':>7}{'median':>8}{'sens':>7}"
          f"{'prec':>7}{'F1':>7}{'false alarms':>14}")
    res = []
    for ms in MIN_SIZES:
        s = summary(rows, ms)
        res.append(s)
        print(f"{ms:>9}{s['dice_mean']:>7.3f}{s['dice_median']:>8.3f}"
              f"{s['sensitivity']:>7.3f}{s['precision']:>7.3f}"
              f"{s['lesion_f1']:>7.3f}{s['false_alarms']:>14}")
    return res


print("VALIDATION")
val_rows = evaluate(VAL_IDS, Path(args.val_root))
val_res = table("Validation, by post-processing size:", val_rows)
best = max(val_res, key=lambda s: s["dice_mean"])["min_size"]
print(f"\n-> best min blob size on validation: {best}")

print("\nTEST")
test_rows = evaluate(TEST_IDS, Path(args.test_root))
test_res = table("Test, by post-processing size (for reference):", test_rows)
t0 = summary(test_rows, 0)
tb = summary(test_rows, best)
print(f"\nFINAL TEST, no post-processing : Dice {t0['dice_mean']:.4f}"
      f" | lesion F1 {t0['lesion_f1']:.3f}"
      f" | found {t0['lesions_found']}/{t0['lesions_gt']}"
      f" | false alarms {t0['false_alarms']}")
print(f"FINAL TEST, min blob {best} (val) : Dice {tb['dice_mean']:.4f}"
      f" | lesion F1 {tb['lesion_f1']:.3f}"
      f" | found {tb['lesions_found']}/{tb['lesions_gt']}"
      f" | false alarms {tb['false_alarms']}")
print("\nLesion detection rate by size (test, no post-processing):")
for k, v in t0.items():
    if k.startswith("detect_"):
        print(f"  {k[7:]:>14}: {v}")
json.dump({"val": val_res, "test": test_res, "chosen_min_size": best,
           "test_rows": test_rows}, open(run / "lesion_eval.json", "w"),
          indent=2)
print("\nsaved", run / "lesion_eval.json")
# END OF FILE
