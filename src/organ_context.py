"""Organ context of a case: TotalSegmentator organ masks and where the lesion lies.

The relations are geometry only (NFR-1): for every organ, how much of the lesion
lies inside it and the shortest distance between lesion and organ.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

ORGANS = ["adrenal_gland_left", "adrenal_gland_right", "kidney_left", "kidney_right", "liver", "spleen"]


def find_totalsegmentator() -> str:
    """The TotalSegmentator command: $TOTALSEG, else the one of this environment, else the one on the PATH."""
    here = os.path.join(os.path.dirname(sys.executable), "TotalSegmentator")
    return os.environ.get("TOTALSEG") or (here if os.path.exists(here) else shutil.which("TotalSegmentator")
                                          or "TotalSegmentator")


def organ_device(name: str = "auto") -> str:
    """TotalSegmentator's name of the device: gpu (NVIDIA), mps (Apple silicon) or cpu."""
    if name != "auto":
        return name
    from promptable import pick_device
    return {"cuda": "gpu", "mps": "mps"}.get(pick_device().type, "cpu")


def run_totalsegmentator(ct_path: str, out_dir: str, totalseg: str = "", device: str = "auto",
                         organs=ORGANS) -> list[str]:
    """Organ masks of the CT, one NIfTI file per organ, on the grid of the CT."""
    os.makedirs(out_dir, exist_ok=True)
    totalseg, device = totalseg or find_totalsegmentator(), organ_device(device)
    cmd = [totalseg, "-i", ct_path, "-o", out_dir, "--roi_subset", *organs, "--device", device, "--quiet"]
    subprocess.run(cmd, check=True, capture_output=True)
    files = sorted(glob.glob(os.path.join(out_dir, "*.nii.gz")))
    missing = set(organs) - {os.path.basename(f)[:-7] for f in files}
    if missing:
        raise RuntimeError(f"TotalSegmentator wrote no mask for {sorted(missing)}")
    return files


def relations(lesion: np.ndarray, organ_dir: str, spacing) -> list[dict]:
    """Overlap and shortest distance between the lesion and every organ mask."""
    out = []
    voxel_ml = float(np.prod(spacing)) / 1000.0
    lesion_ml = float(lesion.sum()) * voxel_ml
    for f in sorted(glob.glob(os.path.join(organ_dir, "*.nii.gz"))):
        organ = np.asanyarray(nib.load(f).dataobj) > 0
        name = os.path.basename(f)[:-7]
        rec = {"organ": name, "organ_ml": round(float(organ.sum()) * voxel_ml, 1)}
        if not organ.any() or not lesion.any():
            rec.update(overlap_ml=0.0, overlap_pct=0.0, distance_mm=None)
            out.append(rec)
            continue
        inter = float((lesion & organ).sum()) * voxel_ml
        rec["overlap_ml"] = round(inter, 2)
        rec["overlap_pct"] = round(100.0 * inter / lesion_ml, 1) if lesion_ml else 0.0
        if inter > 0:
            rec["distance_mm"] = 0.0
        else:
            # distance from every voxel to the organ, evaluated on the lesion, in a joint box
            both = lesion | organ
            idx = np.argwhere(both)
            lo, hi = idx.min(0), idx.max(0) + 1
            box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            dist = ndimage.distance_transform_edt(~organ[box], sampling=spacing)
            rec["distance_mm"] = round(float(dist[lesion[box]].min()), 1)
        out.append(rec)
    return out
