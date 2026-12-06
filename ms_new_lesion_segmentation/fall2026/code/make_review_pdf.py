"""
make_review_pdf.py - iPad-friendly review PDF (GoodNotes): one case per page.

Each page: the 3 pictures that matter, zoomed big (baseline | follow-up |
AI prediction), the same 3 as full slices for location, big tick boxes per
lesion and room to write. If Dr. Hourany already reviewed the same patient
and slice (+-3) in the template, her answer is printed on the page.

Needs the outputs of make_validation.py (cases/*.json and nifti/*). No GPU.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from scipy import ndimage

FILES = {"base": "baseline_0p5_norm_padded.nii.gz",
         "foll": "followup_registered_0p5_norm_padded.nii.gz",
         "gt": "label_0p5_padded.nii.gz"}
CONN = ndimage.generate_binary_structure(3, 3)

ap = argparse.ArgumentParser()
ap.add_argument("--run_name", default="final_attn_drive")
ap.add_argument("--runs_root", default="/content/drive/MyDrive/ms_runs")
ap.add_argument("--src", default="/content/drive/MyDrive/ms_preprocessed")
ap.add_argument("--template", default="")
ap.add_argument("--only", default="FP", choices=["all", "FP", "FN"])
ap.add_argument("--min_fn", type=int, default=1)
ap.add_argument("--min_fp", type=int, default=8, help="must match make_validation.py")
ap.add_argument("--subjects", nargs="*", default=None)
ap.add_argument("--reviewer", default="Dr. Hourany")
args = ap.parse_args()
OUT = Path(args.runs_root) / args.run_name / "validation"


def find_file(sub, key):
    for p in (Path(args.src) / sub / FILES[key], Path(args.src) / f"{sub}_{FILES[key]}"):
        if p.exists():
            return p
    raise FileNotFoundError(f"{sub}: no {FILES[key]} under {args.src}")


def components(mask, other, min_size):
    """Same as make_validation.py, so lesion numbers match the Word doc."""
    lab, n = ndimage.label(mask, structure=CONN)
    out = []
    if n == 0:
        return out
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    hit = ndimage.maximum(other, lab, range(1, n + 1))
    boxes = ndimage.find_objects(lab)
    for i in range(n):
        if hit[i] or sizes[i] < min_size:
            continue
        sl = boxes[i]
        k = sl[2].start + int(np.argmax((lab[sl] == i + 1).sum(axis=(0, 1))))
        rows, cols = np.where(lab[..., k] == i + 1)
        out.append(dict(size=int(sizes[i]), slice=k,
                        box=[int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())]))
    return out


def template_answers(path):
    """{patient: [(slice, [(label, checked)], comment)]} from the reviewed template."""
    res = {}
    if not path:
        return res
    import docx
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    cur_p = cur = None
    for p in docx.Document(path).paragraphs:
        txt = p.text.strip()
        m = re.search(r"Patient\s+(\d+)", txt)
        if p.style.name.startswith("Heading 1") and m:
            cur_p = m.group(1); res.setdefault(cur_p, []); cur = None
            continue
        m = re.search(r"Case\s*\d+\s*\S*\s*Slice\s+(\d+)", txt)
        if p.style.name.startswith("Heading") and m and cur_p:
            cur = {"slice": int(m.group(1)), "opts": [], "comment": ""}
            res[cur_p].append(cur)
            continue
        if cur is None:
            continue
        if txt.startswith("Comments"):
            cur["comment"] = txt.split(":", 1)[-1].strip(" _")
            continue
        opt, prefix = None, ""
        for el in p._p.iter(W + "t", W + "br"):
            if el.tag == W + "br":
                opt, prefix = None, ""
                continue
            for ch in el.text or "":
                if ch in "☐☒":
                    opt = [prefix.strip() + " " if prefix.strip() else "", ch == "☒"]
                    cur["opts"].append(opt)
                elif opt is not None:
                    opt[0] += ch
                else:
                    prefix += ch
    return res


def answer_text(r):
    ticked = [o[0].strip(" :") for o in r["opts"] if o[1]]
    s = "ticked: " + ("; ".join(ticked) if ticked else "nothing")
    if r["comment"]:
        s += f"  |  comment: {r['comment']}"
    return s


def gray(img):
    lo, hi = np.percentile(img, [1, 99.5])
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)


def show(ax, img, boxes, W, title, lw=2.5, fs=16, cmap=None):
    ax.imshow(np.rot90(img), cmap=cmap, interpolation="nearest")
    ax.set_title(title, fontsize=fs, weight="bold"); ax.axis("off")
    # no marks on the image: the coloured lesions are the only annotation


def tickbox(fig, x, y, label, size=0.022):
    fig.patches.append(Rectangle((x, y), size * 0.7, size, transform=fig.transFigure,
                                 fill=False, linewidth=2, edgecolor="black"))
    fig.text(x + size * 1.1, y + size * 0.15, label, fontsize=17)


def page(pdf, sub, dates, case, les, base, foll, gt, pred, prev):
    k = case["slice"]
    b, f, g, p = gray(base[..., k]), gray(foll[..., k]), gt[..., k], pred[..., k]
    W = b.shape[1]
    ov = np.stack([f] * 3, -1)
    ov[g & ~p] = [0, 1, 0]; ov[p & ~g] = [1, 0, 0]; ov[p & g] = [1, 1, 0]
    r0 = min(l["box"][0] for l in les); r1 = max(l["box"][1] for l in les)
    c0 = min(l["box"][2] for l in les); c1 = max(l["box"][3] for l in les)
    half = max(r1 - r0, c1 - c0) // 2 + 30
    half = max(half, 45)
    cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
    zr = slice(max(cr - half, 0), min(cr + half, b.shape[0]))
    zc = slice(max(cc - half, 0), min(cc + half, W))
    zb = [(l["n"], [l["box"][0] - zr.start, l["box"][1] - zr.start,
                    l["box"][2] - zc.start, l["box"][3] - zc.start]) for l in les]
    fb = [(l["n"], l["box"]) for l in les]
    Wz = zc.stop - zc.start

    fig = plt.figure(figsize=(11.69, 8.27))                     # A4 landscape
    nfp = sum(l["type"] == "FP" for l in les); nfn = len(les) - nfp
    kind = " + ".join(x for x in [f"{nfp} possible false positive{'s' if nfp > 1 else ''}" if nfp else "",
                                  f"{nfn} possible missed lesion{'s' if nfn > 1 else ''}" if nfn else ""] if x)
    fig.text(0.03, 0.955, f"Patient {sub}   ·   Case {case['case']}   ·   Axial slice {k}",
             fontsize=22, weight="bold")
    fig.text(0.03, 0.915, f"{kind}     Baseline {dates[0]}  →  Follow-up {dates[1]}", fontsize=13,
             color="#444")
    gs = fig.add_gridspec(2, 3, left=0.03, right=0.66, top=0.88, bottom=0.04,
                          height_ratios=[1.55, 1], hspace=0.12, wspace=0.04)
    show(fig.add_subplot(gs[0, 0]), b[zr, zc], zb, Wz, "1. BASELINE (before)", cmap="gray")
    show(fig.add_subplot(gs[0, 1]), f[zr, zc], zb, Wz, "2. FOLLOW-UP (after)", cmap="gray")
    show(fig.add_subplot(gs[0, 2]), ov[zr, zc], zb, Wz, "3. AI (red) / GT (green)")
    for j, (img, t) in enumerate([(b, "baseline, full slice"), (f, "follow-up, full slice"),
                                  (ov, "overlay, full slice")]):
        show(fig.add_subplot(gs[1, j]), img, fb, W, t, lw=1.5, fs=10,
             cmap="gray" if j < 2 else None)

    x0, y = 0.69, 0.84
    fig.text(x0, y, f"{args.reviewer}'s assessment", fontsize=17, weight="bold"); y -= 0.06
    for l in les:
        fig.text(x0, y, f"Lesion {l['n']}" + (" (AI found, no GT)" if l["type"] == "FP"
                                              else " (GT, AI missed)"), fontsize=15, weight="bold")
        y -= 0.05
        if l["type"] == "FP":
            tickbox(fig, x0 + 0.01, y, "New lesion"); y -= 0.045
            tickbox(fig, x0 + 0.01, y, "Enlarged"); y -= 0.045
            tickbox(fig, x0 + 0.01, y, "False positive"); y -= 0.06
        else:
            tickbox(fig, x0 + 0.01, y, "True lesion (missed)"); y -= 0.045
            tickbox(fig, x0 + 0.01, y, "Not a new lesion"); y -= 0.06
        if y < 0.36:
            break
    if prev:
        fig.text(x0, y, "Already in Aline's doc:", fontsize=12, weight="bold", color="#0a5"); y -= 0.035
        for r in prev[:2]:
            fig.text(x0, y, f"slice {r['slice']}: {answer_text(r)}", fontsize=10.5, color="#0a5",
                     wrap=True); y -= 0.05
        fig.text(x0, y + 0.012, "(check it is the same spot)", fontsize=9.5, color="#0a5"); y -= 0.03
    fig.text(x0, min(y, 0.30), "Comments:", fontsize=15, weight="bold")
    for i in range(5):
        yy = min(y, 0.30) - 0.05 - i * 0.05
        fig.lines.append(plt.Line2D([x0, 0.97], [yy, yy], transform=fig.transFigure,
                                    color="#bbb", linewidth=1))
    fig.text(x0, 0.045, "Codes: new · enlarged · old lesion · artefact", fontsize=9, color="#666")
    fig.text(x0, 0.02, "intensity · outside · unsure", fontsize=9, color="#666")
    pdf.savefig(fig); plt.close(fig)


def read_dates(path):
    d = {}
    if not path:
        return d
    import docx
    cur = None
    for p in docx.Document(path).paragraphs:
        m = re.search(r"Patient\s+(\S+)", p.text)
        if p.style.name.startswith("Heading 1") and m:
            cur = m.group(1)
        m = re.search(r"Baseline Date:\s*(\S+).*Follow-up Date:\s*(\S+)", p.text)
        if cur and m:
            d[cur] = (m.group(1), m.group(2))
    return d


def main():
    dates = read_dates(args.template)
    prev_all = template_answers(args.template)
    infos = [json.load(open(f)) for f in sorted((OUT / "cases").glob("*.json"))]
    if args.subjects:
        infos = [i for i in infos if i["subject"] in args.subjects]
    tag = f"{args.only}" + (f"_minFN{args.min_fn}" if args.min_fn > 1 else "")
    out = OUT / f"Review_{args.run_name}_{tag}_ipad.pdf"
    n_pages = n_reused = 0
    with PdfPages(out) as pdf:
        for info in infos:
            sub = info["subject"]
            wanted = []
            for c in info["cases"]:
                keep = [l for l in c["lesions"] if args.only in ("all", l["type"])
                        and not (l["type"] == "FN" and l["size_vox"] < args.min_fn)]
                if keep:
                    wanted.append(c)
            if not wanted:
                continue
            base = np.asarray(nib.load(str(find_file(sub, "base"))).dataobj, dtype=np.float32)
            foll = np.asarray(nib.load(str(find_file(sub, "foll"))).dataobj, dtype=np.float32)
            gt = np.asarray(nib.load(str(find_file(sub, "gt"))).dataobj) > 0.5
            pred = np.asarray(nib.load(str(OUT / "nifti" / f"{sub}_pred_mask_0p5.nii.gz")).dataobj) > 0
            fps = components(pred, gt, args.min_fp)
            fns = components(gt, pred, 1)
            for c in fps: c["type"] = "FP"
            for c in fns: c["type"] = "FN"
            for c in wanted:
                les = sorted([x for x in fps + fns if x["slice"] == c["slice"]],
                             key=lambda x: (x["type"], x["box"][0]))
                for j, l in enumerate(les, 1):
                    l["n"] = j
                les = [l for l in les if args.only in ("all", l["type"])
                       and not (l["type"] == "FN" and l["size"] < args.min_fn)]
                prev = [r for r in prev_all.get(sub, []) if abs(r["slice"] - c["slice"]) <= 3]
                n_reused += bool(prev)
                page(pdf, sub, dates.get(sub, ("____", "____")), c, les, base, foll, gt, pred, prev)
                n_pages += 1
            print(f"{sub}: {len(wanted)} pages", flush=True)
    print(f"\nsaved {out}  ({n_pages} pages, {n_reused} already reviewed in the template)")


if __name__ == "__main__":
    main()
# END OF FILE
