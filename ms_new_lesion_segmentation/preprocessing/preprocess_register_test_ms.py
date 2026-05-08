import json
from pathlib import Path

import numpy as np
import nibabel as nib
import nibabel.processing as nibproc
import SimpleITK as sitk


OUT_ROOT = Path("/content/drive/MyDrive/ms_registered_data")

TEST_PATHS = {
    "01668999": {
        "t1": "/content/drive/MyDrive/14 MS patients/01668999/01668999_20171116.nii.gz",
        "t2": "/content/drive/MyDrive/14 MS patients/01668999/01668999_20180405.nii.gz",
        "mask": "/content/drive/MyDrive/14 MS patients/01668999/Segmentation-label.nii.gz",
    },
    "01722254": {
        "t1": "/content/drive/MyDrive/14 MS patients/01722254/01722254_20190221.nii.gz",
        "t2": "/content/drive/MyDrive/14 MS patients/01722254/01722254_20190801.nii.gz",
        "mask": "/content/drive/MyDrive/14 MS patients/01722254/Segmentation-label.nii.gz",
    },
    "01888003": {
        "t1": "/content/drive/MyDrive/14 MS patients/01888003/01888003_20210502.nii.gz",
        "t2": "/content/drive/MyDrive/14 MS patients/01888003/01888003_20210516.nii.gz",
        "mask": "/content/drive/MyDrive/14 MS patients/01888003/Segmentation-label.nii.gz",
    },
    "01001835": {
        "t1": "/content/drive/MyDrive/50 patients/01001835/01001835_20160923.nii.gz",
        "t2": "/content/drive/MyDrive/50 patients/01001835/01001835_20171026.nii.gz",
        "mask": "/content/drive/MyDrive/50 patients/01001835/Segmentation-label.nii.gz",
    },
    "01003818": {
        "t1": "/content/drive/MyDrive/50 patients/01003818/01003818_20180214.nii.gz",
        "t2": "/content/drive/MyDrive/50 patients/01003818/01003818_20181023.nii.gz",
        "mask": "/content/drive/MyDrive/50 patients/01003818/Segmentation-Segment_1-label.nii.gz",
    },
    "01270947": {
        "t1": "/content/drive/MyDrive/50 patients/01270947/01270947_20151029.nii.gz",
        "t2": "/content/drive/MyDrive/50 patients/01270947/01270947_20170112.nii.gz",
        "mask": "/content/drive/MyDrive/50 patients/01270947/Segmentation-Segment_1-label.nii.gz",
    },
    "01296641": {
        "t1": "/content/drive/MyDrive/50 patients/01296641/01296641_20160324.nii.gz",
        "t2": "/content/drive/MyDrive/50 patients/01296641/01296641_20171123.nii.gz",
        "mask": "/content/drive/MyDrive/50 patients/01296641/Segmentation-Segment_1-label.nii.gz",
    },
    "01339318": {
        "t1": "/content/drive/MyDrive/50 patients/01339318/01339318_20161114.nii.gz",
        "t2": "/content/drive/MyDrive/50 patients/01339318/01339318_20170617.nii.gz",
        "mask": "/content/drive/MyDrive/50 patients/01339318/Segmentation-Segment_1-label.nii.gz",
    },
    "01344041": {
        "t1": "/content/drive/MyDrive/50 patients/01344041/01344041_20160627.nii.gz",
        "t2": "/content/drive/MyDrive/50 patients/01344041/01344041_20191119.nii.gz",
        "mask": "/content/drive/MyDrive/50 patients/01344041/Segmentation-Segment_1-label.nii.gz",
    },
    "01350625": {
        "t1": "/content/drive/MyDrive/50 patients/01350625/01350625_20150527.nii.gz",
        "t2": "/content/drive/MyDrive/50 patients/01350625/01350625_20160825.nii.gz",
        "mask": "/content/drive/MyDrive/50 patients/01350625/Segmentation-Segment_1-label.nii.gz",
    },
}


def load_img(path: Path):
    return nib.load(str(path))


def nib_to_sitk(img_nib):
    arr = img_nib.get_fdata().astype(np.float32)
    arr_sitk = np.transpose(arr, (2, 1, 0))  # nib (H,W,Z) -> sitk (Z,W,H)

    img_sitk = sitk.GetImageFromArray(arr_sitk)

    spacing = img_nib.header.get_zooms()[:3]
    img_sitk.SetSpacing((float(spacing[0]), float(spacing[1]), float(spacing[2])))

    origin = tuple(float(x) for x in img_nib.affine[:3, 3])
    img_sitk.SetOrigin(origin)

    direction_matrix = img_nib.affine[:3, :3].astype(np.float64)
    norms = np.linalg.norm(direction_matrix, axis=0, keepdims=True) + 1e-8
    direction_cols = direction_matrix / norms
    img_sitk.SetDirection(tuple(direction_cols.flatten(order="F")))

    return img_sitk


def sitk_to_nib(img_sitk, ref_nib):
    arr = sitk.GetArrayFromImage(img_sitk)   # (Z,W,H)
    arr = np.transpose(arr, (2, 1, 0))       # back to (H,W,Z)
    return nib.Nifti1Image(arr.astype(np.float32), ref_nib.affine)


def register_followup_to_baseline_rigid(t1_img_nib, t2_img_nib):
    fixed = nib_to_sitk(t1_img_nib)
    moving = nib_to_sitk(t2_img_nib)

    fixed = sitk.Cast(fixed, sitk.sitkFloat32)
    moving = sitk.Cast(moving, sitk.sitkFloat32)

    initial_transform = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    registration_method = sitk.ImageRegistrationMethod()
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(0.10)
    registration_method.SetInterpolator(sitk.sitkLinear)

    registration_method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0,
        minStep=1e-4,
        numberOfIterations=100,
        gradientMagnitudeTolerance=1e-8,
    )
    registration_method.SetOptimizerScalesFromPhysicalShift()

    registration_method.SetShrinkFactorsPerLevel([4, 2, 1])
    registration_method.SetSmoothingSigmasPerLevel([2, 1, 0])
    registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    registration_method.SetInitialTransform(initial_transform, inPlace=False)

    final_transform = registration_method.Execute(fixed, moving)

    moving_resampled = sitk.Resample(
        moving,
        fixed,
        final_transform,
        sitk.sitkLinear,
        0.0,
        moving.GetPixelID(),
    )

    return moving_resampled


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    summary = []

    for sub, paths in TEST_PATHS.items():
        print(f"\nProcessing test subject {sub}...")

        t1_path = Path(paths["t1"])
        t2_path = Path(paths["t2"])
        mask_path = Path(paths["mask"])

        if not t1_path.exists():
            print(f"[SKIP] Missing T1: {t1_path}")
            continue
        if not t2_path.exists():
            print(f"[SKIP] Missing T2: {t2_path}")
            continue
        if not mask_path.exists():
            print(f"[SKIP] Missing mask: {mask_path}")
            continue

        sub_dir = OUT_ROOT / sub
        sub_dir.mkdir(parents=True, exist_ok=True)

        t1_img = nib.as_closest_canonical(load_img(t1_path))
        t2_img = nib.as_closest_canonical(load_img(t2_path))
        mask_img = nib.as_closest_canonical(load_img(mask_path))

        print(f"  T1 shape:   {t1_img.shape}")
        print(f"  T2 shape:   {t2_img.shape}")
        print(f"  Mask shape: {mask_img.shape}")

        # Save canonical T1 reference
        t1_out = sub_dir / "t1_ref.nii.gz"
        nib.save(t1_img, str(t1_out))

        # Resample mask to T1 grid if needed
        if t1_img.shape != mask_img.shape:
            print(f"  [WARN] Resampling mask to T1 grid")
            mask_img = nibproc.resample_from_to(mask_img, t1_img, order=0)

        mask_out = sub_dir / "mask_on_t1_grid.nii.gz"
        nib.save(mask_img, str(mask_out))

        # Register T2 -> T1
        if t1_img.shape != t2_img.shape:
            print(f"  [WARN] Registering T2 to T1 grid because shapes differ")
        else:
            print(f"  [INFO] Shapes match, still applying rigid registration")

        t2_reg_sitk = register_followup_to_baseline_rigid(t1_img, t2_img)
        t2_reg_nib = sitk_to_nib(t2_reg_sitk, t1_img)

        t2_out = sub_dir / "t2_registered_to_t1.nii.gz"
        nib.save(t2_reg_nib, str(t2_out))

        summary.append({
            "subject": sub,
            "t1_ref": str(t1_out),
            "t2_registered": str(t2_out),
            "mask_on_t1_grid": str(mask_out),
            "t1_shape": list(t1_img.shape),
            "t2_original_shape": list(t2_img.shape),
            "mask_final_shape": list(mask_img.shape),
        })

        print(f"  [OK] Saved registered files to: {sub_dir}")

    summary_path = OUT_ROOT / "registered_test_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone preprocessing test subjects.")
    print("Saved registered data to:", OUT_ROOT)
    print("Saved summary to:", summary_path)


if __name__ == "__main__":
    main()
