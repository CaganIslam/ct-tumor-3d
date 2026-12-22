"""Clicks per tumor on the review page, scored on the whole tumor.

`hpc/loop_finder.py` runs on a crop around the organ masks and scores only the part of a tumor inside the
crop; large tumors reach out of it (18 of the 52 Adrenal-ACC tumors by more than 1%, one lies fully outside).
This script repeats the comparison on the whole scan with the masks the review page starts from:

- suggestion first: the page's ticked suggestions that touch the main tumor (a wrong one is unticked, which
  is counted apart, not as a click), then correction clicks;
- click first: an empty scan, a click at the centre of the tumor, then correction clicks.

The simulated doctor clicks the most interior point of the largest error region (`src/prompts.py`) and stops
at --accept or after --max-clicks clicks. The outline of the first arm then becomes a 3D model, as after Confirm, and its
volume and surface are compared with the outline. Writes one JSON per case; cases already written are skipped.

Usage: .venv/bin/python src/review_loop.py --cases out/adrenal_acc --finder out/finder_A --out out/review_loop
"""
import argparse
import glob
import json
import os
import tempfile
import time

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from prompts import Prompt, correction_click, dice, first_prompt, lesion_components
from review_server import Review


def arm(model, target, start, first, accept, max_clicks):
    """Dice after each step (the first value is the start mask when there is one), the clicks and the last mask."""
    pred, out, prompts = start if start is not None else np.zeros_like(target), [], []
    if start is not None:
        out.append(round(dice(pred, target), 4))
        if out[0] >= accept:
            return out, prompts, pred
    model.set_initial_mask(start if start is not None and start.any() else None)
    while len(prompts) < max_clicks and (not out or out[-1] < accept):
        if not prompts and first is not None:
            prompts.append(first)
        else:
            c = correction_click(pred, target)
            if c is None:
                break
            prompts.append(Prompt(round=len(prompts) + 1, kind="point", ijk=c[0], positive=c[1],
                                  rule="largest error region"))
        pred, _ = model.segment(prompts)
        pred = np.asarray(pred) > 0
        out.append(round(dice(pred, target), 4))
    return out, prompts, pred


def surface_distance(mesh, mask, affine):
    """Mean and 95th percentile of the distance between the 3D model and the voxel outline, both ways, in mm."""
    faces = []
    for ax in range(3):
        for side in (0, 1):
            edge = np.pad(mask, 1)
            gone = np.argwhere(edge & ~np.roll(edge, 1 - 2 * side, ax)) - 1.0
            gone[:, ax] += side - 0.5
            faces.append(gone)
    outline = nib.affines.apply_affine(affine, np.concatenate(faces))
    model = np.concatenate([mesh.vertices, mesh.triangles_center])
    d = np.concatenate([cKDTree(outline).query(model)[0], cKDTree(model).query(outline)[0]])
    return round(float(d.mean()), 2), round(float(np.percentile(d, 95)), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default="out/adrenal_acc")
    ap.add_argument("--finder", default="out/finder_A")
    ap.add_argument("--out", default="out/review_loop")
    ap.add_argument("--accept", type=float, default=0.85)
    ap.add_argument("--max-clicks", type=int, default=5)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from promptable import load_model
    model = load_model("nninteractive", a.device)
    with tempfile.TemporaryDirectory() as tmp:
        page = Review(argparse.Namespace(cases=[a.cases], finder=a.finder, review=tmp, no_model=True, doctor=False,
                                         device="cpu", reviewer=None, worklist=None))
        for p in sorted(glob.glob(os.path.join(a.cases, "*", "manifest.json"))):
            cid = os.path.basename(os.path.dirname(p))
            path = os.path.join(a.out, cid + ".json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            ticked = [c["rank"] for c in (page.candidates(cid) or {"shown": []})["shown"] if c["preselect"]]
            page.open_case(cid, set(ticked))
            expert = page.case["ref"]
            target = lesion_components(expert)[0]
            opened = dice(page.case["mask"], expert)
            keep = []
            for r in ticked:
                page.open_case(cid, {r})
                if (page.case["mask"] & target).any():
                    keep.append(r)
            page.open_case(cid, set(keep))
            start = page.case["mask"]
            model.set_volume(np.asanyarray(nib.load(page.manifest(cid)["ct"]).dataobj).astype(np.float32))
            rec = {"case": cid, "tumor_ml": round(float(target.sum()) * page.case["ml"], 2), "ticked": ticked,
                   "unticked": [r for r in ticked if r not in keep], "dice_as_opened": round(opened, 4),
                   "click_first": arm(model, target, None, first_prompt(expert), a.accept, a.max_clicks)[0]}
            rec["suggestion_first"], clicks, page.case["mask"] = arm(model, target, start, None, a.accept, a.max_clicks)
            affine = page.case["affine"]
            rec["suggestion_clicks"] = [{"mm": [round(float(x), 1) for x in nib.affines.apply_affine(affine, c.ijk)],
                                         "add": bool(c.positive)} for c in clicks]
            mesh, ml = page.build_mesh(cid, "lesion.stl"), float(page.case["mask"].sum()) * page.case["ml"]
            if mesh is not None:  # the end of the chain: the 3D model of the corrected outline
                mean, p95 = surface_distance(mesh, page.case["mask"], affine)
                rec["mesh"] = {"outline_ml": round(ml, 2), "mesh_ml": round(float(mesh.volume) / 1000, 2), "closed": bool(mesh.is_watertight),
                               "deviation_pct": round(100 * (float(mesh.volume) / 1000 - ml) / ml, 2), "distance_mean_mm": mean, "distance_p95_mm": p95}
            rec["seconds"] = round(time.time() - t0, 1)
            json.dump(rec, open(path, "w"), indent=1)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
