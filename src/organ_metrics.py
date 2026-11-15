"""Compare TotalSegmentator kidney masks with the expert annotation of KiTS23.

Usage:
    python src/organ_metrics.py <expert_labels.nii.gz> <totalsegmentator_dir>

<expert_labels.nii.gz>  label map of KiTS23: 1 kidney, 2 tumor, 3 cyst
<totalsegmentator_dir>  folder with kidney_left.nii.gz and kidney_right.nii.gz

Prints one JSON object: volumes in mL, the Dice coefficient of the
TotalSegmentator kidney mask against the expert kidney label (alone, and
together with tumor and cyst), and the share of expert tumor voxels that
TotalSegmentator labels as kidney.
"""
import json
import os
import sys

import nibabel as nib
import numpy as np


def load(path):
    img = nib.load(path)
    return np.asanyarray(img.dataobj), [float(z) for z in img.header.get_zooms()[:3]]


def dice(a, b):
    total = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / total) if total else float("nan")


def main(expert_path, seg_dir):
    gt, spacing = load(expert_path)
    ml = float(np.prod(spacing)) / 1000.0  # voxel volume in mL
    left, _ = load(os.path.join(seg_dir, "kidney_left.nii.gz"))
    right, _ = load(os.path.join(seg_dir, "kidney_right.nii.gz"))
    ts = (left > 0) | (right > 0)
    kidney, tumor, cyst = gt == 1, gt == 2, gt == 3
    tumor_voxels = float(tumor.sum())
    print(json.dumps({
        "shape": [int(s) for s in gt.shape],
        "spacing_mm": [round(z, 3) for z in spacing],
        "expert_kidney_ml": round(float(kidney.sum()) * ml, 1),
        "expert_tumor_ml": round(tumor_voxels * ml, 2),
        "expert_cyst_ml": round(float(cyst.sum()) * ml, 1),
        "ts_kidney_ml": round(float(ts.sum()) * ml, 1),
        "dice_ts_vs_kidney_only": round(dice(ts, kidney), 3),
        "dice_ts_vs_kidney_plus_masses": round(dice(ts, gt > 0), 3),
        "tumor_voxels_labelled_kidney_pct":
            round(100.0 * float((ts & tumor).sum()) / tumor_voxels, 1) if tumor_voxels else None,
        "tumor_slices": int(np.any(tumor, axis=(1, 2)).sum()),
    }))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
