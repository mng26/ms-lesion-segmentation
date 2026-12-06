"""
make_validation.py - files for the manual (radiologist) validation of our model.

For every test patient it:
  1. runs the trained model (default: our 2.5D Attention U-Net, final_attn_drive)
  2. brings the prediction back to the ORIGINAL 0.5 mm grid (512 axial slices,
     numbered 0..511 like the radiologist sees them) and saves it as NIfTI
  3. finds every possible False Positive (AI blob touching no ground truth)
     and possible False Negative (ground-truth lesion the AI never touched)
  4. saves one picture per case slice, and at the end one Word review document
     in the same format as the template.

Resumable: a patient already done is skipped (delete its json to redo it).
"""
import argparse, json, re, time
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage

FILES = {"base": "baseline_0p5_norm_padded.nii.gz",
         "foll": "followup_registered_0p5_norm_padded.nii.gz",
         "gt": "label_0p5_padded.nii.gz"}
CONN = ndimage.generate_binary_structure(3, 3)            # 26-connectivity

ap = argparse.ArgumentParser()
ap.add_argument("--run_name", default="final_attn_drive")
ap.add_argument("--model", default="attention", choices=["baseline", "unet25d", "attention"])
ap.add_argument("--runs_root", default="/content/drive/MyDrive/ms_runs")
ap.add_argument("--data_1mm", default="/content/local_1mm")          # model input
ap.add_argument("--src", default="/content/drive/MyDrive/ms_preprocessed")  # 0.5 mm NIfTI
ap.add_argument("--subjects", nargs="*", default=None)               # default: 40 test
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--min_fp", type=int, default=8,
                help="ignore AI blobs smaller than this many 0.5 mm voxels (8 = one 1 mm voxel)")
ap.add_argument("--save_prob", action="store_true", help="also save the probability map (big)")
ap.add_argument("--template", default="", help="template .docx: reuse its styles and dates")
ap.add_argument("--reviewer", default="Dr. Hourany")
ap.add_argument("--docx_only", action="store_true", help="only rebuild the Word file")
ap.add_argument("--min_fn", type=int, default=1,
                help="Word/csv only: skip missed GT lesions smaller than this (0.5 mm voxels)")
ap.add_argument("--only", default="all", choices=["all", "FP", "FN"],
                help="Word/csv only: which case types to include")
args = ap.parse_args()

OUT = Path(args.runs_root) / args.run_name / "validation"
for d in ("nifti", "pngs", "cases"):
    (OUT / d).mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ helpers
def find_file(sub, key):
    for p in (Path(args.src) / sub / FILES[key], Path(args.src) / f"{sub}_{FILES[key]}"):
        if p.exists():
            return p
    hits = list((Path(args.src) / sub).glob(f"*{FILES[key]}")) if (Path(args.src) / sub).exists() else []
    if hits:
        return hits[0]
    raise FileNotFoundError(f"{sub}: no {FILES[key]} under {args.src}")


def upsample(prob, shape):
    """1 mm probability -> original 0.5 mm grid (trilinear)."""
    try:
        import torch
        import torch.nn.functional as F
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        t = torch.from_numpy(prob.astype(np.float32))[None, None].to(dev)
        t = F.interpolate(t, size=tuple(shape), mode="trilinear", align_corners=False)
        return t[0, 0].cpu().numpy()
    except ImportError:                                      # fallback (testing only)
        f = [s / p for s, p in zip(shape, prob.shape)]
        out = ndimage.zoom(prob.astype(np.float32), f, order=1)
        pad = [(0, max(s - o, 0)) for s, o in zip(shape, out.shape)]
        return np.pad(out, pad)[: shape[0], : shape[1], : shape[2]]


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def components(mask, other, min_size):
    """Blobs of `mask` that touch nothing in `other`: [(label_id, size, best_slice, bbox)]."""
    lab, n = ndimage.label(mask, structure=CONN)
    out = []
    if n == 0:
        return lab, out
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    hit = ndimage.maximum(other, lab, range(1, n + 1))
    boxes = ndimage.find_objects(lab)
    for i in range(n):
        if hit[i] or sizes[i] < min_size:
            continue
        sl = boxes[i]
        sub = lab[sl] == i + 1
        per_slice = sub.sum(axis=(0, 1))
        k = sl[2].start + int(np.argmax(per_slice))
        m2 = lab[..., k] == i + 1
        rows, cols = np.where(m2)
        out.append(dict(label=i + 1, size=int(sizes[i]), slice=k,
                        box=[int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())]))
    return lab, out


def rot(img):
    return np.rot90(img)


def rot_box(box, W):
    """box in (row, col) of the un-rotated slice -> matplotlib (x, y, w, h) after rot90."""
    r0, r1, c0, c1 = box                     # rot90: (r, c) -> x = r, y = W-1-c
    y0, y1 = W - 1 - c1, W - 1 - c0
    return r0, y0, r1 - r0 + 1, y1 - y0 + 1


def draw(sub, k, base, foll, gt, pred, prob, lesions, d3, path):
    """Same layout as the reviewed template: 6 panels, coloured lesions, no marks."""
    b, f, g, p, pr = base[..., k], foll[..., k], gt[..., k] > 0, pred[..., k], prob[..., k]

    def gray(img):
        lo, hi = np.percentile(img, [1, 99.5])
        return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)

    fg = gray(f)

    def washed(mask, color):                      # light follow-up + coloured lesion
        rgb = np.stack([0.55 * fg + 0.25] * 3, -1)
        rgb[mask] = color
        return rgb

    ov = np.stack([0.75 * fg] * 3, -1)
    ov[g & ~p] = [0, 1, 0]; ov[p & ~g] = [1, 0, 0]; ov[p & g] = [1, 1, 0]
    what = "GT + Prediction" if g.any() and p.any() else ("Prediction only" if p.any() else "GT only")
    fig, ax = plt.subplots(1, 6, figsize=(24, 5))
    panels = [(gray(b), "Baseline FLAIR", "gray"), (fg, "Follow up FLAIR", "gray"),
              (washed(g, [0, 0.8, 0]), "Ground truth", None),
              (washed(p, [0.9, 0, 0]), "Prediction", None),
              (ov, "Overlay\nGreen = GT, Red = Pred, Yellow = both", None),
              (pr, "Prediction probability", "hot")]
    for a, (img, t, cm) in zip(ax, panels):
        im = a.imshow(rot(img), cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None,
                      interpolation="nearest")
        a.set_title(t, fontsize=12); a.axis("off")
    fig.colorbar(im, ax=ax[5], fraction=0.046)
    fig.suptitle(f"Test patient {sub} | Axial slice {k} | {what} | Full volume Dice = {d3:.4f}",
                 fontsize=15)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ per patient
def run_patients():
    import torch
    from train_new import build_model, load_patient, to_device, predict_probs, TEST_IDS
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    model, _, n = build_model(args.model, dev)
    ck = torch.load(Path(args.runs_root) / args.run_name / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    subs = args.subjects or TEST_IDS
    for i, sub in enumerate(subs, 1):
        js = OUT / "cases" / f"{sub}.json"
        if js.exists():
            print(f"[{i}/{len(subs)}] {sub}: already done, skipping")
            continue
        t = time.time()
        s = to_device(load_patient(args.data_1mm, sub, 256), dev)
        prob1 = predict_probs(model, s, n, 32, amp).cpu().numpy()
        del s
        process(sub, prob1)
        print(f"[{i}/{len(subs)}] {sub}: done in {time.time() - t:.0f}s", flush=True)


def process(sub, prob1):
    ref = nib.load(str(find_file(sub, "base")))
    base = np.asarray(ref.dataobj, dtype=np.float32)
    foll = np.asarray(nib.load(str(find_file(sub, "foll"))).dataobj, dtype=np.float32)
    gt = np.asarray(nib.load(str(find_file(sub, "gt"))).dataobj) > 0.5
    prob = upsample(prob1, base.shape)
    pred = prob >= args.thr
    d3 = dice(pred, gt)

    img = nib.Nifti1Image(pred.astype(np.uint8), ref.affine, ref.header)
    img.set_data_dtype(np.uint8)
    nib.save(img, str(OUT / "nifti" / f"{sub}_pred_mask_0p5.nii.gz"))
    if args.save_prob:
        pimg = nib.Nifti1Image(prob.astype(np.float32), ref.affine, ref.header)
        pimg.set_data_dtype(np.float32)
        nib.save(pimg, str(OUT / "nifti" / f"{sub}_pred_prob_0p5.nii.gz"))

    _, fps = components(pred, gt, args.min_fp)
    _, fns = components(gt, pred, 1)
    for c in fps: c["type"] = "FP"
    for c in fns: c["type"] = "FN"
    by_slice = {}
    for c in fps + fns:
        by_slice.setdefault(c["slice"], []).append(c)
    cases = []
    for ci, k in enumerate(sorted(by_slice), 1):
        les = sorted(by_slice[k], key=lambda c: (c["type"], c["box"][0]))
        for j, l in enumerate(les, 1):
            l["n"] = j
        png = OUT / "pngs" / f"{sub}_slice{k:03d}.png"
        draw(sub, k, base, foll, gt, pred, prob, les, d3, png)
        cases.append({"case": ci, "slice": k, "png": png.name,
                      "lesions": [{"n": l["n"], "type": l["type"], "size_vox": l["size"]}
                                  for l in les]})
    info = {"subject": sub, "dice_0p5": d3, "n_slices": int(base.shape[2]),
            "shape": list(base.shape), "gt_vox": int(gt.sum()), "pred_vox": int(pred.sum()),
            "n_fp": len(fps), "n_fn": len(fns), "cases": cases}
    json.dump(info, open(OUT / "cases" / f"{sub}.json", "w"), indent=2)
    print(f"   {sub}: Dice {d3:.3f} | {len(fps)} possible FP, {len(fns)} possible FN"
          f" -> {len(cases)} case slices | shape {base.shape}")


# ------------------------------------------------------------------ Word + csv
def read_dates(path):
    dates = {}
    if not path:
        return dates
    import docx
    cur = None
    for p in docx.Document(path).paragraphs:
        m = re.search(r"Patient\s+(\S+)", p.text)
        if p.style.name.startswith("Heading 1") and m:
            cur = m.group(1)
        m = re.search(r"Baseline Date:\s*(\S+).*Follow-up Date:\s*(\S+)", p.text)
        if cur and m:
            dates[cur] = (m.group(1), m.group(2))
    return dates


def build_docx():
    import docx
    from docx.shared import Inches
    infos = [json.load(open(f)) for f in sorted((OUT / "cases").glob("*.json"))]
    if not infos:
        print("no patients processed yet"); return
    dates = read_dates(args.template)
    doc = docx.Document(args.template) if args.template else docx.Document()
    if args.template:                                  # keep styles, drop the content
        body = doc.element.body
        for el in list(body):
            if not el.tag.endswith("sectPr"):
                body.remove(el)
    doc.add_paragraph("MS New Lesion Segmentation - Cases for Neuroradiological Review", style="Title")
    doc.add_paragraph(
        f"Model: {args.run_name} ({args.model}), threshold {args.thr}. The following cases "
        "were identified automatically on the test cohort and require neuroradiological "
        "confirmation. Slices are axial, numbered 0 to 511 as in the original NIfTI volumes. "
        "For each case the slice shows the baseline FLAIR, follow-up FLAIR, ground truth, "
        "AI prediction, overlay and prediction probability. When a slice has several "
        "lesions, they are numbered from left to right in the image (AI-only lesions first).")
    rows = []
    CHECK = "☐"
    for info in infos:
        sub = info["subject"]
        kept = []
        for c in info["cases"]:
            les = [l for l in c["lesions"]
                   if (args.only in ("all", l["type"]))
                   and not (l["type"] == "FN" and l["size_vox"] < args.min_fn)]
            if les:
                kept.append((c, les))
        if not kept:
            continue
        doc.add_heading(f"Patient {sub}", level=1)
        bd, fd = dates.get(sub, ("__________", "__________"))
        doc.add_heading(f"Baseline Date: {bd} \t\tFollow-up Date: {fd}", level=2)
        for c, les in kept:
            nfp = sum(l["type"] == "FP" for l in les); nfn = len(les) - nfp
            doc.add_heading(f"Case {c['case']} - Slice {c['slice']}", level=2)
            parts = []
            if nfp: parts.append(f"{nfp} False Positives" if nfp > 1 else "False Positive")
            if nfn: parts.append(f"{nfn} False Negatives" if nfn > 1 else "False Negative")
            p = doc.add_paragraph(); p.add_run("Initial classification: ").bold = True
            p.add_run("Possible " + " and ".join(parts))
            reasons = []
            if nfp: reasons.append("AI prediction is present without a corresponding ground-truth annotation")
            if nfn: reasons.append("ground-truth lesion is present, but no AI prediction was identified")
            p = doc.add_paragraph(); p.add_run("Reason for review: ").bold = True
            txt = "; ".join(reasons)
            p.add_run(txt[0].upper() + txt[1:] + ".")
            doc.add_picture(str(OUT / "pngs" / c["png"]), width=Inches(6.5))
            p = doc.add_paragraph(); p.add_run(f"{args.reviewer}'s assessment:").bold = True
            for l in les:
                tag = f"Lesion {l['n']}: " if len(les) > 1 else ""
                if l["type"] == "FP":
                    txt = f"{tag}{CHECK}  New lesion    {CHECK}  False Positive"
                else:
                    txt = f"{tag}{CHECK}  True lesion / False Negative    {CHECK}  Not a new lesion"
                q = doc.add_paragraph()
                if tag:
                    q.add_run(tag).bold = True
                    q.add_run(txt[len(tag):])
                else:
                    q.add_run(txt)
                rows.append([sub, c["case"], c["slice"], l["n"], l["type"], l["size_vox"], c["png"]])
            p = doc.add_paragraph(); p.add_run("Comments: ").bold = True
            p.add_run("_" * 40)
    tag = "" if (args.only == "all" and args.min_fn <= 1) else f"_{args.only}_minFN{args.min_fn}"
    docx_path = OUT / f"Review_{args.run_name}{tag}.docx"
    doc.save(str(docx_path))
    with open(OUT / f"cases{tag}.csv", "w") as f:
        f.write("patient,case,slice,lesion,type,size_voxels_0p5mm,picture,assessment,comment\n")
        for r in rows:
            f.write(",".join(map(str, r)) + ",,\n")
    with open(OUT / "summary.csv", "w") as f:
        f.write("patient,dice_0p5mm,gt_voxels,pred_voxels,possible_FP,possible_FN,case_slices\n")
        for i in infos:
            f.write(f"{i['subject']},{i['dice_0p5']:.4f},{i['gt_vox']},{i['pred_vox']},"
                    f"{i['n_fp']},{i['n_fn']},{len(i['cases'])}\n")
    nfp = sum(i["n_fp"] for i in infos); nfn = sum(i["n_fn"] for i in infos)
    print(f"\n{len(infos)} patients | mean Dice (0.5 mm) "
          f"{np.mean([i['dice_0p5'] for i in infos]):.4f} | {nfp} possible FP, {nfn} possible FN"
          f" | {len(rows)} lesions in this document")
    sizes = sorted(l["size_vox"] for i in infos for c in i["cases"] for l in c["lesions"]
                   if l["type"] == "FN")
    if sizes:
        print("missed GT lesion sizes (0.5 mm voxels): " + ", ".join(
            f"<{t}: {sum(x < t for x in sizes)}" for t in (8, 30, 100, 400)) +
            f", >=400: {sum(x >= 400 for x in sizes)}")
    print("saved", docx_path)
    print("saved", OUT / f"cases{tag}.csv", "and", OUT / "summary.csv")


if __name__ == "__main__":
    if not args.docx_only:
        run_patients()
    build_docx()
# END OF FILE
