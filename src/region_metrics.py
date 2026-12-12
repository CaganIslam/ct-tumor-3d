"""Lesion-level check of predicted regions against an expert label map.

Usage:
    python src/region_metrics.py --labels <expert.nii.gz> --lesion-labels 2 3 \
        --scope-labels 1 2 3 --pred <mask.nii.gz> [<mask.nii.gz> ...]

All predicted masks are merged into one region mask (any non-zero voxel).
Expert lesions are the connected components of the voxels whose label is in
--lesion-labels, taken as one class. The scope is the set of voxels whose label
is in --scope-labels: the part of the scan where the dataset labels every
lesion (for KiTS23, the kidneys with their masses).

Reported:
- per expert lesion: volume, whether any predicted voxel overlaps it (hit), and
  the share of its voxels that are covered;
- predicted regions (connected components): how many overlap an expert lesion,
  how many lie in the scope without touching a lesion (false positives), and
  how many lie outside the scope (cannot be judged with this label map);
- Dice of the merged region mask against all expert lesions.

Connectivity is 26 (full 3D neighborhood). Output is one JSON object.
"""
import argparse
import json

import nibabel as nib
import numpy as np
from scipy import ndimage

FULL = np.ones((3, 3, 3), dtype=bool)


def load(path):
    img = nib.load(path)
    return np.asanyarray(img.dataobj), [float(z) for z in img.header.get_zooms()[:3]]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--lesion-labels", type=int, nargs="+", required=True)
    p.add_argument("--scope-labels", type=int, nargs="+", required=True)
    p.add_argument("--pred", nargs="+", required=True)
    a = p.parse_args()

    gt, spacing = load(a.labels)
    ml = float(np.prod(spacing)) / 1000.0
    lesion = np.isin(gt, a.lesion_labels)
    scope = np.isin(gt, a.scope_labels)
    pred = np.zeros(gt.shape, dtype=bool)
    for path in a.pred:
        m, _ = load(path)
        if m.shape != gt.shape:
            raise SystemExit(f"shape mismatch: {path} {m.shape} vs {gt.shape}")
        pred |= m > 0

    les_cc, n_les = ndimage.label(lesion, structure=FULL)
    lesions = []
    for i in range(1, n_les + 1):
        comp = les_cc == i
        covered = int((comp & pred).sum())
        labels_in = sorted(int(v) for v in np.unique(gt[comp]))
        lesions.append({"id": i, "labels": labels_in, "volume_ml": round(float(comp.sum()) * ml, 2),
                        "hit": covered > 0, "covered_pct": round(100.0 * covered / float(comp.sum()), 1)})

    pred_cc, n_pred = ndimage.label(pred, structure=FULL)
    on_lesion = in_scope_fp = outside = 0
    fp_volumes = []
    for i in range(1, n_pred + 1):
        comp = pred_cc == i
        if (comp & lesion).any():
            on_lesion += 1
        elif (comp & scope).any():
            in_scope_fp += 1
            fp_volumes.append(round(float(comp.sum()) * ml, 2))
        else:
            outside += 1

    inter = float((pred & lesion).sum())
    total = float(pred.sum() + lesion.sum())
    print(json.dumps({
        "labels": a.labels,
        "pred": a.pred,
        "expert_lesions": len(lesions),
        "lesions_hit": sum(l["hit"] for l in lesions),
        "lesions": lesions,
        "pred_regions": n_pred,
        "pred_regions_on_lesion": on_lesion,
        "pred_regions_false_positive_in_scope": in_scope_fp,
        "false_positive_volumes_ml": fp_volumes,
        "pred_regions_outside_scope": outside,
        "pred_volume_ml": round(float(pred.sum()) * ml, 2),
        "dice_all_lesions": round(2.0 * inter / total, 3) if total else None,
    }))


if __name__ == "__main__":
    main()
