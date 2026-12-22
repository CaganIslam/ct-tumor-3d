"""Clicks per tumor on the review page, scored on the whole tumor.

`hpc/loop_finder.py` runs on a crop around the organ masks and scores only the part of a tumor inside the
crop; large tumors reach out of it (18 of the 52 Adrenal-ACC tumors by more than 1%, one lies fully outside).
This script repeats the comparison on the whole scan with the masks the review page starts from:

- suggestion first: the page's ticked suggestions that touch the main tumor (a wrong one is unticked, which
  is counted apart, not as a click), then correction clicks;
- click first: an empty scan, a click at the centre of the tumor, then correction clicks.

The simulated doctor clicks the most interior point of the largest error region (`src/prompts.py`) and stops
at --accept or after --max-clicks clicks. Writes one JSON per case; cases already written are skipped.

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

from prompts import Prompt, correction_click, dice, first_prompt, lesion_components
from review_server import Review


def arm(model, target, start, first, accept, max_clicks):
    """Dice after each step; the first value is the start mask when there is one."""
    pred, out, prompts = start if start is not None else np.zeros_like(target), [], []
    if start is not None:
        out.append(round(dice(pred, target), 4))
        if out[0] >= accept:
            return out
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
    return out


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
                   "suggestion_first": arm(model, target, start, None, a.accept, a.max_clicks),
                   "click_first": arm(model, target, None, first_prompt(expert), a.accept, a.max_clicks)}
            rec["seconds"] = round(time.time() - t0, 1)
            json.dump(rec, open(path, "w"), indent=1)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
