"""Lesion-level detection metrics (FROC) of the region finder.

Usage:
    python src/froc.py --cases cases.json [--threshold 0.5] [--min-iou 0.1] [--out froc.json]
    python src/froc.py --selftest

cases.json is a list of {"id", "prob", "ref"} where "ref" is a label map with
the values of make_finder_labels.py: 1 lesion, 0 background inside the scope,
2 outside the scope (ignored). Lesions are the connected components of the
value 1. Candidates come from candidates.py at --threshold and are scored by
their highest probability. A candidate is a hit if its IoU with a lesion is at
least --min-iou (default 0.1, as in picai_eval; 0 means any overlap, which lets
one huge region "find" every lesion); otherwise it is a false
positive if most of its voxels lie inside the scope, and is ignored if most lie
outside. Each lesion counts once. The script reports the FROC curve and the
sensitivity at 1/8, 1/4, 1/2, 1, 2, 4 and 8 false positives per scan, and their
mean (as in LUNA16).
"""
import argparse
import json

import nibabel as nib
import numpy as np
from scipy import ndimage

import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling modules, also under python -I
from candidates import FULL, load_prob

FP_RATES = (0.125, 0.25, 0.5, 1, 2, 4, 8)


def score_case(prob, ref, threshold=0.5, min_iou=0.1):
    """Return (n_lesions, events) with events = [(score, kind, lesion_id)], kind in hit/fp."""
    les_cc, n_les = ndimage.label(ref == 1, structure=FULL)
    cand_cc, n_c = ndimage.label(prob >= threshold, structure=FULL)
    events = []
    for i, sl in enumerate(ndimage.find_objects(cand_cc), start=1):
        comp = cand_cc[sl] == i
        score = float(prob[sl][comp].max())
        ids = np.unique(les_cc[sl][comp])
        ids = ids[ids > 0]
        hit = None
        for lid in ids:
            les = les_cc == lid
            inter = float((les[sl] & comp).sum())
            iou = inter / float(les.sum() + comp.sum() - inter)
            if iou >= min_iou and inter > 0:
                hit = int(lid)
                break
        if hit is not None:
            events.append((score, "hit", hit))
        else:
            inside = float((ref[sl][comp] == 0).sum()) / float(comp.sum())
            if inside >= 0.5:
                events.append((score, "fp", None))
    return n_les, events


def froc(cases_events, n_scans):
    """FROC points from all events; each lesion is counted at its best score."""
    total = sum(n for n, _ in cases_events)
    pts = []
    flat = []
    for ci, (_, ev) in enumerate(cases_events):
        best = {}
        for s, kind, lid in ev:
            if kind == "hit":
                best[lid] = max(best.get(lid, 0.0), s)
            else:
                flat.append((s, "fp", None))
        flat += [(s, "hit", (ci, lid)) for lid, s in best.items()]
    for t in sorted({s for s, _, _ in flat}, reverse=True):
        hits = sum(1 for s, k, _ in flat if k == "hit" and s >= t)
        fps = sum(1 for s, k, _ in flat if k == "fp" and s >= t)
        pts.append({"threshold": round(t, 4), "sensitivity": hits / total if total else 0.0, "fp_per_scan": fps / n_scans})
    table = {}
    for r in FP_RATES:
        ok = [p["sensitivity"] for p in pts if p["fp_per_scan"] <= r]
        table[str(r)] = round(max(ok), 4) if ok else 0.0
    return {"lesions": total, "scans": n_scans, "points": pts, "sensitivity_at_fp": table,
            "mean_sensitivity": round(float(np.mean(list(table.values()))), 4)}


def selftest():
    shape = (40, 40, 40)
    ref = np.full(shape, 2, np.uint8)
    ref[5:35, 5:35, 5:35] = 0                      # scope
    ref[10:14, 10:14, 10:14] = 1                    # lesion A (found, p=0.9)
    ref[25:29, 25:29, 25:29] = 1                    # lesion B (missed)
    prob = np.zeros(shape, np.float32)
    prob[10:14, 10:14, 10:14] = 0.9                 # hit
    prob[20:23, 8:11, 8:11] = 0.7                   # false positive inside the scope
    prob[0:3, 0:3, 0:3] = 0.95                      # outside the scope: ignored
    n, ev = score_case(prob, ref)
    assert n == 2, n
    kinds = sorted(k for _, k, _ in ev)
    assert kinds == ["fp", "hit"], kinds
    r = froc([(n, ev)], 1)
    assert r["sensitivity_at_fp"]["0.125"] == 0.5 and r["sensitivity_at_fp"]["1"] == 0.5, r
    print("selftest ok:", json.dumps(r["sensitivity_at_fp"]))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cases")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-iou", type=float, default=0.1)
    p.add_argument("--out")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    cases = json.load(open(a.cases))
    results = []
    for c in cases:
        ref_img = nib.load(c["ref"])
        ref = np.asanyarray(ref_img.dataobj)
        prob = load_prob(c["prob"], ref.shape)
        results.append(score_case(prob, ref, a.threshold, a.min_iou))
    out = froc(results, len(cases))
    text = json.dumps(out, indent=1)
    if a.out:
        open(a.out, "w").write(text)
    print(json.dumps({k: out[k] for k in ("lesions", "scans", "sensitivity_at_fp", "mean_sensitivity")}))


if __name__ == "__main__":
    main()
