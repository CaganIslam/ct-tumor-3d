"""Candidate regions of the region finder, ranked by confidence.

Usage:
    python src/candidates.py --prob <probabilities.npz|.nii.gz> --ref <image.nii.gz>
        [--threshold 0.5] [--min-volume-ml 0.05] [--organs <totalsegmentator_dir>] [--out cands.json]

The probability map is the foreground probability of the finder: an nnU-Net
.npz (key "probabilities", channel 1 is the region class) or a NIfTI file.
nnU-Net stores arrays in (z, y, x) order; the map is transposed when its shape
is the reverse of the reference image. Voxels at or above --threshold are grouped
into connected components (26-neighborhood); each candidate gets its highest
and mean probability, volume, centroid in mm and, if organ masks are given,
the organ it overlaps most. Candidates are sorted by highest probability.
"""
import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

FULL = np.ones((3, 3, 3), dtype=bool)


def load_prob(path, ref_shape):
    if path.endswith(".npz"):
        prob = np.load(path)["probabilities"][1]
    else:
        prob = np.asanyarray(nib.load(path).dataobj).astype(np.float32)
    if prob.shape != tuple(ref_shape) and prob.shape == tuple(ref_shape)[::-1]:
        prob = prob.transpose(2, 1, 0)
    if prob.shape != tuple(ref_shape):
        raise SystemExit(f"probability shape {prob.shape} does not match image {tuple(ref_shape)}")
    return prob


def find_candidates(prob, spacing, affine=None, threshold=0.5, min_volume_ml=0.05, organs=None, scope=None):
    ml = float(np.prod(spacing)) / 1000.0
    cc, n = ndimage.label(prob >= threshold, structure=FULL)
    out = []
    for i, sl in enumerate(ndimage.find_objects(cc), start=1):
        comp = cc[sl] == i
        vol = float(comp.sum()) * ml
        if vol < min_volume_ml:
            continue
        p = prob[sl][comp]
        c = np.argwhere(comp).mean(0) + [s.start for s in sl]
        cand = {"max_prob": round(float(p.max()), 4), "mean_prob": round(float(p.mean()), 4),
                "volume_ml": round(vol, 3), "centroid_voxel": [round(float(x), 1) for x in c]}
        if affine is not None:
            cand["centroid_mm"] = [round(float(x), 1) for x in (affine @ np.append(c, 1.0))[:3]]
        if organs:
            best, best_n = None, 0
            for name, m in organs.items():
                k = int((m[sl] & comp).sum())
                if k > best_n:
                    best, best_n = name, k
            cand["organ"] = best
        if scope:  # share of the region inside each target organ's area
            cand["in_scope"] = {name: round(float(m[sl][comp].mean()), 3) for name, m in scope.items()}
        out.append(cand)
    out.sort(key=lambda d: -d["max_prob"])
    for rank, cand in enumerate(out, start=1):
        cand["rank"] = rank
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prob", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-volume-ml", type=float, default=0.05)
    p.add_argument("--organs")
    p.add_argument("--out")
    a = p.parse_args()
    ref = nib.load(a.ref)
    spacing = [float(s) for s in ref.header.get_zooms()[:3]]
    prob = load_prob(a.prob, ref.shape[:3])
    organs = None
    if a.organs:
        organs = {os.path.basename(f).replace(".nii.gz", ""): np.asanyarray(nib.load(f).dataobj) > 0
                  for f in sorted(glob.glob(os.path.join(a.organs, "*.nii.gz")))}
    cands = find_candidates(prob, spacing, ref.affine, a.threshold, a.min_volume_ml, organs)
    text = json.dumps({"threshold": a.threshold, "candidates": cands}, indent=1)
    if a.out:
        open(a.out, "w").write(text)
    print(text if len(cands) <= 20 else json.dumps({"n_candidates": len(cands), "top": cands[:5]}, indent=1))


if __name__ == "__main__":
    main()
