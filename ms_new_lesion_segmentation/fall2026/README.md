# Fall 2026: 100-patient AUBMC cohort

This folder continues the VIP project above. It has this semester's code, report and presentation.

**Report:** [`report/Marita Gereige_Report.pdf`](report/) (LaTeX source in `report/overleaf/`)
**Presentation:** [`presentation/`](presentation/)

## What was done
1. Made last year's training about 3× faster (2.9 h → 1.1 h per run) with the same results.
2. Moved to the supervisor's fixed 100-patient split (50 train / 10 val / 40 test), downsampled from 0.5 mm to 1 mm.
3. Tuned lesion-slice sampling (0.9 → 0.3) and trained up to 1000 epochs with early stopping (patience 100).
4. Compared the 2D baseline with the 2.5D Attention U-Net on the same 40 test patients.
5. Tested cosine learning rate, scSE and CBAM (on the old 21/5/10 split).
6. Exported all predictions at 0.5 mm (NIfTI) for expert review and manually verified 10 test patients.

## Main results (40 test patients, threshold 0.5)

| Model | Test Dice | Median |
|---|---:|---:|
| 2D subtraction U-Net (baseline) | 0.372 | 0.397 |
| **2.5D Attention U-Net (ours)** | **0.418** (0.411 ± 0.006 over 3 runs) | **0.506** |
| 2.5D Attention U-Net + cosine LR | 0.387 | 0.397 |

Ours is better on 26/40 patients (paired Wilcoxon p = 0.025).

## Code (`code/`)

| Script | What it does |
|---|---|
| `fast_train.py`, `ms_reproduce_and_time.ipynb` | Faster version of last year's training, plus timing and reproduction on the old split |
| `exp_old.py` | Attention experiments on the old split (`--att gate/scse/cbam`, `--sched none/cosine`) |
| `new_split.py` | The supervisor's fixed 100-patient split |
| `convert_new_data.py` | Converts the 0.5 mm data to 1 mm `.npy` (run once: `--group trainval`, then `--group test`) |
| `train_new.py` | Training and testing on the 100-patient split |
| `eval_lesions.py` | Lesion-wise evaluation and small-blob removal |
| `compare_patient.py` | Runs all models on the same patients (`--table`, `--subjects ...`) |
| `make_pngs.py` | Prediction pictures for a run |
| `make_validation.py` | 0.5 mm NIfTI predictions, possible FP/FN cases and the review document |
| `make_review_pdf.py` | Review PDF, one case per page |

### Example (Colab)
The scripts import the models from last year's files, so copy them next to the `train_21_*.py` scripts in `ms_new_lesion_segmentation/` before running.

```bash
python convert_new_data.py --group trainval
python convert_new_data.py --group test
# our model
python train_new.py --run_name attn --model attention --epochs 1000 --patience 100 \
    --lesion_slice_prob 0.3 --thr 0.5 --test_root /content/drive/MyDrive/ms_new_1mm
# baseline
python train_new.py --run_name baseline --model baseline --epochs 1000 --patience 100 \
    --lesion_slice_prob 0.3 --thr 0.5 --test_root /content/drive/MyDrive/ms_new_1mm
```

The AUBMC MRI data and the patient-level review files are not included, for privacy reasons.
