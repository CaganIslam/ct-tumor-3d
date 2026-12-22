"""Lesion-level detection results of the region finder from the JSON files of test_finder.py.

A candidate is a hit when it overlaps a reference lesion of a target organ under the hit rule
(--rule iou: IoU >= --min-iou, default 0.1; --rule any: any overlap). Each lesion counts once.
A candidate that hits nothing is a false positive when most of its voxels lie inside the adrenal or
spleen scope (organ mask dilated by 10 mm) and most do not lie on a lesion of another organ;
otherwise it is ignored (outside the region where every lesion is labelled).

Reports, per organ and overall: lesions, FROC sensitivity at 1/8 ... 8 false positives per scan
(and their mean), sensitivity and false positives per scan at the operating point (score >= 0.5),
sensitivity by lesion size, and the Dice of the finder's mask on the lesions it found.

--main-only keeps only the largest reference lesion of each scan (for sets with one tumour per patient
whose masks are split into pieces, such as Adrenal-ACC); a candidate on another piece is ignored.

Usage: python eval_finder.py DIR [DIR ...] [--rule iou|any] [--min-iou 0.1] [--main-only] [--json out.json]
"""
import argparse
import glob
import json
import os

FP_RATES = (0.125, 0.25, 0.5, 1, 2, 4, 8)
SIZES = ((0, 5, "<5 mL"), (5, 20, "5-20 mL"), (20, 1e12, ">20 mL"))


MAIN_ONLY = False


def kept_lesions(rec):
    ls = rec["lesions"]
    if MAIN_ONLY and ls:
        return [max(ls, key=lambda lz: lz["volume_ml"])]
    return ls


def events(rec, rule, min_iou):
    """[(score, kind, organ, lesion_id)] with kind hit or fp, plus the lesions of the case."""
    lesions = {lz["id"]: lz for lz in kept_lesions(rec)}
    out, found = [], set()
    for c in rec["candidates"]:
        if any(h["lesion"] not in lesions for h in c["hits"]) and not any(h["lesion"] in lesions for h in c["hits"]):
            continue  # only on a dropped piece of the main tumour
        ok = [h for h in c["hits"] if h["lesion"] in lesions
              and (h["iou"] >= min_iou if rule == "iou" else h["overlap_voxels"] > 0)]
        if ok:
            best = max(ok, key=lambda h: h["iou"])
            if best["lesion"] not in found:
                found.add(best["lesion"])
                out.append((c["max_prob"], "hit", lesions[best["lesion"]]["organ"], best["lesion"]))
            continue
        organ, share = max(c["in_scope"].items(), key=lambda kv: kv[1])
        if share >= 0.5 and c["other_lesion_share"] < 0.5:
            out.append((c["max_prob"], "fp", organ, None))
    return out, list(lesions.values())


def froc(evts, n_lesions, n_scans):
    evts = sorted(evts, key=lambda e: -e[0])
    tp = fp = 0
    curve = []
    for score, kind, *_ in evts:
        if kind == "hit":
            tp += 1
        else:
            fp += 1
        curve.append((fp / n_scans, tp / n_lesions if n_lesions else 0.0, score))
    sens = {}
    for r in FP_RATES:
        ok = [s for f, s, _ in curve if f <= r]
        sens[r] = max(ok) if ok else 0.0
    return sens


def summary(recs, organ, rule, min_iou):
    evts, lesions = [], []
    for r in recs:
        e, ls = events(r, rule, min_iou)
        evts += [x for x in e if organ in (None, x[2])]
        lesions += [lz for lz in ls if organ in (None, lz["organ"])]
    n_scans = len(recs)
    if not lesions:
        return None
    sens = froc(evts, len(lesions), n_scans)
    op_hits = {(x[3], i) for i, r in enumerate(recs) for x in events(r, rule, min_iou)[0]
               if x[1] == "hit" and x[0] >= 0.5 and organ in (None, x[2])}
    op_fp = sum(1 for x in evts if x[1] == "fp" and x[0] >= 0.5)
    found_ids = {(r["case"], x[3]) for r in recs for x in events(r, rule, min_iou)[0]
                 if x[1] == "hit" and x[0] >= 0.5}
    by_size = {}
    for lo, hi, name in SIZES:
        sub = [(r["case"], lz["id"]) for r in recs for lz in kept_lesions(r)
               if organ in (None, lz["organ"]) and lo <= lz["volume_ml"] < hi]
        if sub:
            by_size[name] = (sum(1 for k in sub if k in found_ids), len(sub))
    dices = [lz["dice_finder_mask"] for r in recs for lz in kept_lesions(r)
             if organ in (None, lz["organ"]) and (r["case"], lz["id"]) in found_ids]
    return {"scans": n_scans, "lesions": len(lesions),
            "froc": {str(k): round(v, 3) for k, v in sens.items()},
            "froc_mean": round(sum(sens.values()) / len(sens), 3),
            "sensitivity_at_0.5": round(len(op_hits) / len(lesions), 3),
            "fp_per_scan_at_0.5": round(op_fp / n_scans, 2),
            "by_size_found_of_total": by_size,
            "dice_found_mean": round(sum(dices) / len(dices), 3) if dices else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--rule", choices=["iou", "any"], default="iou")
    ap.add_argument("--min-iou", type=float, default=0.1)
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    global MAIN_ONLY
    MAIN_ONLY = a.main_only
    res = {}
    for d in a.dirs:
        recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]
        res[d] = {o or "all": summary(recs, o, a.rule, a.min_iou) for o in (None, "adrenal", "spleen")}
        print(f"== {d} ({len(recs)} scans, rule {a.rule})")
        for o, s in res[d].items():
            if s:
                print(f"  {o:8s} lesions {s['lesions']:3d}  FROC mean {s['froc_mean']:.3f}  "
                      f"sens@0.5 {s['sensitivity_at_0.5']:.3f}  FP/scan@0.5 {s['fp_per_scan_at_0.5']:.2f}  "
                      f"dice(found) {s['dice_found_mean']}  by size {s['by_size_found_of_total']}")
                print(f"           FROC {s['froc']}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
