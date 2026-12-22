"""Bring a new CT to the review page: organ masks, organ meshes and the region finder, no expert mask.

Usage:
    python src/new_case.py <ct.nii.gz> [--model-dir <finder results folder>] [--totalseg <TotalSegmentator>]
        [--case NAME] [--cases out/new] [--finder out/finder_A] [--device auto] [--organ-device auto]

Without --model-dir the finder does not run: the case opens without suggestions and the lesion is added with clicks.

This is the whole path of the system for a scan nobody has labeled: TotalSegmentator writes the six organ
masks (organ_context.py), their meshes are built in scanner coordinates for the 3D view, and the finder
proposes lesion regions around the adrenal glands and the spleen (finder.py). The case then appears in the
worklist of review_server.py (--cases and --finder as given here), where a clinician keeps or rejects the
proposals, corrects with clicks and accepts the 3D model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ct")
    ap.add_argument("--model-dir", default="", help="trained finder; without it the case has no suggestions")
    ap.add_argument("--totalseg", default="", help="TotalSegmentator command (default: $TOTALSEG or this environment's)")
    ap.add_argument("--case", default=None, help="case name (default: file name without _ct.nii.gz)")
    ap.add_argument("--cases", default="out/new")
    ap.add_argument("--finder", default="out/finder_A")
    ap.add_argument("--device", default="auto", help="device of the finder")
    ap.add_argument("--organ-device", default="auto", help="device of TotalSegmentator (gpu, mps, cpu)")
    a = ap.parse_args()
    from mask_to_mesh import mask_to_mesh
    from organ_context import ORGANS, run_totalsegmentator
    from run_pipeline import to_scanner_frame

    ct_path = os.path.abspath(a.ct)
    case = a.case or os.path.basename(ct_path).replace("_ct.nii.gz", "").replace(".nii.gz", "")
    cdir = os.path.join(a.cases, case)
    os.makedirs(os.path.join(cdir, "models"), exist_ok=True)
    ct = nib.load(ct_path)
    t0 = time.perf_counter()

    organ_dir = os.path.join(cdir, "organs")
    if not all(os.path.exists(os.path.join(organ_dir, o + ".nii.gz")) for o in ORGANS):
        run_totalsegmentator(ct_path, organ_dir, a.totalseg, a.organ_device, ORGANS)
    t_org = time.perf_counter() - t0

    affine = ct.affine
    for o in ORGANS:
        img = nib.load(os.path.join(organ_dir, o + ".nii.gz"))
        sp = [float(z) for z in img.header.get_zooms()[:3]]
        mesh = mask_to_mesh(np.asanyarray(img.dataobj) > 0, sp, o, os.path.join(cdir, "models"))
        if mesh is not None:
            to_scanner_frame(mesh, affine, sp).export(os.path.join(cdir, "models", o + ".stl"))

    rec = None
    if a.model_dir:
        from finder import Finder, from_ras, organ_masks, scope_ras, write_outputs
        t1 = time.perf_counter()
        ras = nib.as_closest_canonical(ct)
        organs = organ_masks(organ_dir, ct.shape[:3])
        scope_r = scope_ras(organs, affine, [float(s) for s in ras.header.get_zooms()[:3]], 10.0)
        finder = Finder(a.model_dir, a.device)
        prob_r, lo, hi = finder.prob_ras(ras, scope_r, 40.0)
        prob = np.ascontiguousarray(from_ras(prob_r, affine))
        rec = write_outputs(case, ct, prob, organs, scope_r, a.finder, 0.25,
                            {"source": "run on this machine", "device": str(finder.predictor.device), "mirroring": False,
                             "seconds": round(time.perf_counter() - t1, 1)})
    man = {"case": case, "dataset": "new scan", "license": None, "ct": ct_path, "expert_mask": None,
           "organ_context": {"tool": "TotalSegmentator (task total, roi_subset)", "dir": "organs", "organs": ORGANS,
                             "seconds": round(t_org, 1)}}
    json.dump(man, open(os.path.join(cdir, "manifest.json"), "w"), indent=1)
    out = {"case": case, "organs_s": round(t_org, 1)}
    if rec:
        out.update(finder_s=rec["seconds"], candidates=len(rec["candidates"]),
                   found=sum(bool(c.get("found")) for c in rec["candidates"]))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
