# MS New Lesion Segmentation Using Longitudinal MRI

This repository contains the cleaned scripts used for a VIP course project on automatic new multiple sclerosis lesion segmentation from longitudinal MRI.

The project was inspired by the MSSEG-2 subtraction-based CNN/U-Net approach and was implemented using longitudinal MS patient data from AUBMC.

## Project Goal

Given a baseline MRI scan and a follow-up MRI scan, the goal is to segment newly appearing MS lesions.

The final registered dataset uses this folder structure:

ms_registered_data/
  patient_id/
    t1_ref.nii.gz
    t2_registered_to_t1.nii.gz
    mask_on_t1_grid.nii.gz

The model input is based on subtraction:

diff(k) = zscore(T2_registered[..., k]) - zscore(T1[..., k])

The best model used a 2.5D input stack:

[diff(k-1), diff(k), diff(k+1)]

## Repository Structure

preprocessing/
  preprocess_register_test_ms.py

train_21_subtraction_baseline.py
test_21_subtraction_baseline.py

train_21_subtraction_25d_unet.py
test_21_subtraction_25d_unet.py

train_21_subtraction_25d_attention.py
test_21_subtraction_25d_attention.py

train_30_subtraction_baseline.py
train_30_subtraction_25d_attention_lsp07.py

## Main Results

| Experiment | Mean Test Dice |
|---|---:|
| 21-patient 2D subtraction baseline | 0.3552 |
| 21-patient 2.5D U-Net | 0.3960 |
| 21-patient 2.5D Attention U-Net | 0.4266 |
| 21-patient 2.5D Attention U-Net + CC20 | 0.4294 |
| 30-patient 2D baseline | 0.3715 |
| 30-patient 2.5D Attention U-Net, lesion_slice_prob=0.7 | 0.4097 |
| 30-patient 2.5D Attention U-Net, lesion_slice_prob=0.7 + CC20 | 0.4121 |

## Notes

The AUBMC MRI data is not included in this repository due to privacy restrictions.

During development, additional debugging was performed, including threshold sweeps, hyperparameter tuning, orientation/shape checks, visual inspection, and connected-component filtering.

Experimental advanced architectures were explored but excluded from the final comparison because training became numerically unstable.
