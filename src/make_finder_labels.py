"""Build the training label map of the region finder with the scope rule.

Usage:
    python src/make_finder_labels.py --labels <expert.nii.gz> --lesion-labels 2 3 \
        --organs <totalsegmentator_dir> --scope kidney_left kidney_right \
        [--margin-mm 10] [--ignore-organs adrenal_gland_left ...] --out <label.nii.gz>

Output values:
    0  background inside the scope (true negative voxels)
    1  lesion, any type (always 1, also outside the scope)
    2  ignore: outside the scope, or inside an organ listed in --ignore-organs
       (nnU-Net leaves these voxels out of the loss; the value must be the
       highest label and be named "ignore" in dataset.json)

The scope is the union of the TotalSegmentator masks named in --scope,
dilated by --margin-mm so that lesions bulging out of an organ stay inside it.
--ignore-organs serves the report-guided rule: when a report mentions a lesion
in an organ that has no mask, that organ (dilated by the same margin) is
ignored. The script prints the share of voxels in each class as JSON.
"""
import argparse
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

BACKGROUND, LESION, IGNORE = 0, 1, 2


def load_mask(organs_dir, name, shape):
    path = os.path.join(organs_dir, name + ".nii.gz")
    if not os.path.exists(path):
        raise SystemExit(f"missing organ mask: {path}")
    m = np.asanyarray(nib.load(path).dataobj) > 0
    if m.shape != shape:
        raise SystemExit(f"shape mismatch: {path} {m.shape} vs {shape}")
    return m


def dilate_mm(mask, spacing, margin_mm):
    """Dilate a binary mask by margin_mm, computed on a crop for speed."""
    if margin_mm <= 0 or not mask.any():
        return mask
    pad = [int(np.ceil(margin_mm / s)) + 1 for s in spacing]
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + np.array(pad) + 1, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    dist = ndimage.distance_transform_edt(~sub, sampling=spacing)
    out = np.zeros_like(mask)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = dist <= margin_mm
    return out


def make_labels(labels_path, lesion_labels, organs_dir, scope, margin_mm=10.0, ignore_organs=()):
    img = nib.load(labels_path)
    gt = np.asanyarray(img.dataobj)
    spacing = [float(s) for s in img.header.get_zooms()[:3]]
    scope_mask = np.zeros(gt.shape, dtype=bool)
    for name in scope:
        scope_mask |= load_mask(organs_dir, name, gt.shape)
    scope_mask = dilate_mm(scope_mask, spacing, margin_mm)
    out = np.full(gt.shape, IGNORE, dtype=np.uint8)
    out[scope_mask] = BACKGROUND
    for name in ignore_organs:
        out[dilate_mm(load_mask(organs_dir, name, gt.shape), spacing, margin_mm)] = IGNORE
    lesion = np.isin(gt, lesion_labels)
    out[lesion] = LESION
    return out, img


def make_labels_from_masks(image_path, lesion_files, organ_files, scope, margin_mm=10.0, ignore_organs=()):
    """Same rule for datasets with separate binary masks (Merlin Plus).

    lesion_files: list of binary lesion masks; organ_files: {organ name: mask path}.
    """
    img = nib.load(image_path)
    shape = img.shape[:3]
    spacing = [float(s) for s in img.header.get_zooms()[:3]]

    def read(path):
        m = np.asanyarray(nib.load(path).dataobj) > 0
        if m.shape != shape:
            raise SystemExit(f"shape mismatch: {path} {m.shape} vs {shape}")
        return m

    scope_mask = np.zeros(shape, dtype=bool)
    for name in scope:
        if name not in organ_files:
            raise SystemExit(f"no mask for scope organ {name}")
        scope_mask |= read(organ_files[name])
    out = np.full(shape, IGNORE, dtype=np.uint8)
    out[dilate_mm(scope_mask, spacing, margin_mm)] = BACKGROUND
    for name in ignore_organs:
        if name in organ_files:
            out[dilate_mm(read(organ_files[name]), spacing, margin_mm)] = IGNORE
    for path in lesion_files:
        out[read(path)] = LESION
    return out, img


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--lesion-labels", type=int, nargs="+", required=True)
    p.add_argument("--organs", required=True)
    p.add_argument("--scope", nargs="+", required=True)
    p.add_argument("--margin-mm", type=float, default=10.0)
    p.add_argument("--ignore-organs", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out, img = make_labels(a.labels, a.lesion_labels, a.organs, a.scope, a.margin_mm, a.ignore_organs)
    hdr = img.header.copy()
    hdr.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(out, img.affine, hdr), a.out)
    n = float(out.size)
    print(json.dumps({"out": a.out, "background_pct": round(100 * (out == 0).sum() / n, 2),
                      "lesion_pct": round(100 * (out == 1).sum() / n, 4),
                      "ignore_pct": round(100 * (out == 2).sum() / n, 2)}))


if __name__ == "__main__":
    main()
