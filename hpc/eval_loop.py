"""Clicks per lesion in the zero-click loop (JSON files of loop_finder.py).

For each lesion and Dice threshold: the clicks the finder-first arm needed (0 when the finder's own mask
already reaches it) and the clicks the click-first arm needed; "not reached" when the threshold was not
reached within the clicks allowed. Reports the share of lesions done with 0, 1, 2, ... clicks, the mean
clicks (not reached counted as max + 1), and both arms' Dice after the first click / at the end.

Usage: python3 eval_loop.py DIR [DIR ...] [--thresholds 0.8 0.85 0.9]
"""
import argparse
import glob
import json
import os


def clicks_to(dices, thr, offset):
    for i, d in enumerate(dices):
        if d >= thr:
            return i + offset
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.8, 0.85, 0.9])
    ap.add_argument("--max-clicks", type=int, default=5)
    a = ap.parse_args()
    for d in a.dirs:
        les = [lz for f in sorted(glob.glob(os.path.join(d, "*.json"))) for lz in json.load(open(f))["lesions"]]
        print(f"== {d}: {len(les)} lesions")
        for organ in ("all", "adrenal", "spleen"):
            sub = [lz for lz in les if organ == "all" or lz["organ"] == organ]
            if not sub or (organ != "all" and len(sub) == len(les)):
                continue
            for thr in a.thresholds:
                for arm, off in (("finder_first", 0), ("click_first", 1)):
                    n = [clicks_to(lz[arm], thr, off) for lz in sub]
                    dist = [sum(1 for x in n if x == k) for k in range(0, a.max_clicks + 1)]
                    miss = sum(1 for x in n if x is None)
                    mean = sum((x if x is not None else a.max_clicks + 1) for x in n) / len(n)
                    print(f"  {organ:7s} n={len(sub):3d} Dice>={thr:.2f} {arm:12s} mean clicks {mean:.2f}  "
                          f"0:{dist[0]:3d} 1:{dist[1]:3d} 2:{dist[2]:3d} 3:{dist[3]:3d} 4:{dist[4]:3d} 5:{dist[5]:3d} "
                          f"not reached:{miss:3d}")
            f0 = [lz["finder_first"][0] for lz in sub]
            c1 = [lz["click_first"][0] for lz in sub]
            print(f"  {organ:7s} Dice with 0 clicks (finder) {sum(f0)/len(f0):.3f} | after 1 click without finder "
                  f"{sum(c1)/len(c1):.3f} | best within budget: finder-first "
                  f"{sum(max(lz['finder_first']) for lz in sub)/len(sub):.3f}, click-first "
                  f"{sum(max(lz['click_first']) for lz in sub)/len(sub):.3f}")


if __name__ == "__main__":
    main()
