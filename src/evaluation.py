"""Summarize the stored rounds and 3D models of a batch run (FR-5, FR-7, SC-2, SC-3).

Usage:
    python src/evaluation.py out/adrenal_acc

Reads every <case>/manifest.json in the folder and writes summary.csv,
summary.json (read by viewer/cases.html) and summary.md next to them. Prints one
JSON object per case. Only cases that went through every step are counted.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np


def case_row(man: dict) -> dict:
    s, m, oc = man["session"], man["models"], man["organ_context"]
    exp = nib.load(man["expert_mask"])
    expert_ml = float((np.asanyarray(exp.dataobj) > 0).sum()) * float(np.prod(exp.header.get_zooms()[:3])) / 1000
    finder = next((r for r in s["rounds"] if r["round"] == 0), None)  # round 0: the finder's candidates
    rounds = [r for r in s["rounds"] if r["round"] >= 1]
    prompts = [r["prompt"] for r in rounds]
    touching = [r["organ"] for r in oc.get("relations", []) if r["distance_mm"] == 0.0]
    return {
        "case": man["case"], "expert_ml": round(expert_ml, 1),
        "rounds": len(rounds), "kept_round": s["approved"]["round"], "accepted": s["approved"]["accepted"],
        "dice_finder": finder["dice"] if finder else None,
        "dice_round_1": rounds[0]["dice"] if rounds else None, "dice_final": s["approved"]["dice"],
        "dice_per_round": [r["dice"] for r in rounds],
        "positive_prompts": sum(p["positive"] for p in prompts),
        "negative_prompts": sum(not p["positive"] for p in prompts),
        "model_seconds": round(sum(r["seconds"] for r in rounds), 1),
        "round_seconds": [r["seconds"] for r in rounds],
        "organ_seconds": oc.get("seconds"),
        "lesion_mask_ml": next(x["mask_ml"] for x in m["structures"] if x["name"] == "lesion"),
        "lesion_mesh_ml": next(x.get("mesh_ml") for x in m["structures"] if x["name"] == "lesion"),
        "lesion_deviation_pct": m["lesion_deviation_pct"], "lesion_within_5pct": m["lesion_within_5pct"],
        "meshes_exported": sum(bool(x.get("exported")) for x in m["structures"]),
        "meshes_watertight": sum(bool(x.get("watertight")) for x in m["structures"]),
        "organs_touching": touching, "nearest_organ": oc.get("nearest_organ"),
        "nearest_distance_mm": oc.get("nearest_distance_mm"),
        "scene": os.path.join(man["case"], m["scene"]),
    }


def fmt_dice(v):
    return "-" if v is None else f"{v:.3f}"


def fmt_dev(v):
    return "not exported" if v is None else f"{v:+.2f}"


def main():
    out = sys.argv[1]
    rows = []
    for path in sorted(glob.glob(os.path.join(out, "*", "manifest.json"))):
        man = json.load(open(path))
        if not {"organs", "session", "relations", "models"} <= set(man.get("steps_done", [])):
            continue
        row = case_row(man)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if not rows:
        sys.exit("no finished case")
    n = len(rows)
    acc = [r for r in rows if r["accepted"]]
    by_round = {k: sum(1 for r in acc if r["rounds"] == k)
                for k in range(min(r["rounds"] for r in rows), max(r["rounds"] for r in rows) + 1)}
    first = [r["dice_round_1"] for r in rows if r["dice_round_1"] is not None]
    with_finder = [r for r in rows if r["dice_finder"] is not None]
    dev = [abs(r["lesion_deviation_pct"]) for r in rows if r["lesion_deviation_pct"] is not None]
    secs = [x for r in rows for x in r["round_seconds"]]
    agg = {
        "dataset": json.load(open(os.path.join(out, rows[0]["case"], "manifest.json")))["dataset"],
        "cases": n, "accepted": len(acc),
        "accepted_after_round": by_round,
        "cases_with_finder": len(with_finder),
        "mean_dice_finder": round(float(np.mean([r["dice_finder"] for r in with_finder])), 3) if with_finder else None,
        "mean_dice_round_1": round(float(np.mean(first)), 3) if first else None,
        "mean_dice_final": round(float(np.mean([r["dice_final"] for r in rows])), 3),
        "median_rounds_accepted": float(np.median([r["rounds"] for r in acc])) if acc else None,
        "lesion_meshes_within_5pct": sum(r["lesion_within_5pct"] for r in rows),
        "max_abs_lesion_deviation_pct": round(max(dev), 2) if dev else None,
        "meshes_exported": sum(r["meshes_exported"] for r in rows),
        "meshes_watertight": sum(r["meshes_watertight"] for r in rows),
        "lesion_meshes_not_exported": sum(r["lesion_deviation_pct"] is None for r in rows),
        "median_model_seconds": round(float(np.median([r["model_seconds"] for r in rows])), 1),
        "round_seconds_median": round(float(np.median(secs)), 2) if secs else None,
        "round_seconds_p90": round(float(np.percentile(secs, 90)), 2) if secs else None,
    }
    json.dump({"summary": agg, "cases": rows}, open(os.path.join(out, "summary.json"), "w"), indent=1)
    lists = ("dice_per_round", "round_seconds", "organs_touching")
    cols = [k for k in rows[0] if k not in lists] + list(lists)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{k: " ".join(map(str, r[k])) for k in lists}})
    md = [f"# Batch run: {agg['dataset']}", "",
          f"- Cases end to end: {n}; region finder: "
          + (f"candidates reviewed in {len(with_finder)} cases (mean Dice of the kept candidates "
             f"{agg['mean_dice_finder']})" if with_finder else "not used, the loop starts from the first click"),
          f"- Accepted by the simulated clinician (Dice >= 0.90 within 5 rounds): {len(acc)} of {n}; "
          f"after round " + ", ".join(f"{k}: {v}" for k, v in by_round.items()),
          f"- Mean Dice after round 1: {agg['mean_dice_round_1']}; of the kept masks: {agg['mean_dice_final']}",
          f"- Lesion meshes within 5% of the mask volume: {agg['lesion_meshes_within_5pct']} of {n} "
          f"(largest deviation {agg['max_abs_lesion_deviation_pct']}%)",
          f"- Closed (watertight) meshes: {agg['meshes_watertight']} of {agg['meshes_exported']} exported structures",
          f"- Model time per round: median {agg['round_seconds_median']} s, 90th percentile "
          f"{agg['round_seconds_p90']} s (laptop GPU, whole volume); per case: median {agg['median_model_seconds']} s", "",
          "| Case | Expert mL | Rounds | Kept round | Accepted | Dice r1 | Dice kept | Mesh deviation % | Organs touching |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['case']} | {r['expert_ml']} | {r['rounds']} | {r['kept_round']} | {'yes' if r['accepted'] else 'no'} | "
                  f"{fmt_dice(r['dice_round_1'])} | {r['dice_final']:.3f} | {fmt_dev(r['lesion_deviation_pct'])} | "
                  f"{', '.join(r['organs_touching']) or '-'} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps({"event": "summary", **agg}))


if __name__ == "__main__":
    main()
