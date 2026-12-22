"""Summary of a review session: clicks, time, size and agreement with the expert mask per case, and the feedback.

Usage:
    python src/review_summary.py out/review_doctor [--json summary.json]

Reads <review>/<case>/log.json (review_server.py) and <review>/feedback/*.json. The Dice against the expert
mask is in the logs even when the page hid it (--doctor), so the report can show how close the clinician's
accepted lesion came to the dataset's mask and how many clicks and seconds it took.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def load(review):
    cases, feedback = [], []
    for p in sorted(glob.glob(os.path.join(review, "*", "log.json"))):
        log = json.load(open(p))
        acc = log.get("accepted")
        if not acc:
            continue
        clicks = [e for e in log["events"] if e["action"] == "click"]
        cases.append({"case": log["case"], "clicks": acc["clicks"], "seconds": acc["seconds"],
                      "lesion_ml": acc["lesion_ml"], "long_axis_mm": (acc.get("long_axis") or {}).get("mm"),
                      "dice_reference": acc.get("dice_reference"),
                      "add": sum(bool(e.get("positive")) for e in clicks),
                      "remove": sum(not e.get("positive") for e in clicks),
                      "undo": sum(e["action"] == "undo" for e in log["events"]),
                      "model_seconds": round(float(np.mean([e["model_seconds"] for e in clicks])), 2) if clicks else None,
                      "kept_candidates": acc.get("kept_candidates")})
    for p in sorted(glob.glob(os.path.join(review, "feedback", "*.json"))):
        feedback.append(json.load(open(p)))
    return cases, feedback


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("review", help="review folder of review_server.py (--review)")
    ap.add_argument("--json", help="also write the summary here")
    a = ap.parse_args()
    cases, feedback = load(a.review)
    # clicks: in the accepted mask; +/- and undo: every click and undo made on the case
    print(f"{'case':24s} {'clicks':>6s} {'+/-':>5s} {'undo':>4s} {'s':>5s} {'mL':>8s} {'axis mm':>8s} {'Dice':>6s}")
    for c in cases:
        dice = f"{c['dice_reference']:.3f}" if c["dice_reference"] is not None else "-"
        axis = f"{c['long_axis_mm']:.1f}" if c["long_axis_mm"] is not None else "-"
        print(f"{c['case']:24s} {c['clicks']:6d} {c['add']:>2d}/{c['remove']:<2d} {c['undo']:4d} {c['seconds']:5.0f} "
              f"{c['lesion_ml']:8.1f} {axis:>8s} {dice:>6s}")
    if cases:
        d = [c["dice_reference"] for c in cases if c["dice_reference"] is not None]
        print(f"{len(cases)} accepted case(s): mean {np.mean([c['clicks'] for c in cases]):.1f} clicks, "
              f"median {np.median([c['seconds'] for c in cases]):.0f} s"
              + (f", mean Dice {np.mean(d):.3f}" if d else ""))
    for f in feedback:
        print(f"\nfeedback {f.get('reviewer') or ''} ({f.get('role') or '-'}, {f.get('years') or '-'}):")
        for k, v in (f.get("answers") or {}).items():
            print(f"  {k:12s} {v}/5")
        for k, v in (f.get("comments") or {}).items():
            if v.strip():
                print(f"  {k}: {v.strip()}")
    if a.json:
        json.dump({"cases": cases, "feedback": feedback}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
