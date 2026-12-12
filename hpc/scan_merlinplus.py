"""Find the Merlin Plus cases with an adrenal or splenic tumour mask, without keeping the 53 GB of masks.

The 25 mask archives (Hugging Face, AbdomenAtlas/MerlinPlus) are streamed one after the other. For every
case the file names are counted; every tumour or lesion file (any organ, about 1,200 masks, small) is
written to OUT/<case>/segmentations/, and for cases with an adrenal or splenic tumour also the adrenal
and spleen organ masks.
Everything else passes through memory only.

Writes OUT/file_name_counts.json (how often each file name occurs, to see how tumour masks are named),
OUT/tumour_cases.csv (case, tumour files) and prints progress per archive.

Usage: python3 scan_merlinplus.py OUT   (host Python, standard library only)
"""
import csv
import json
import os
import sys
import tarfile
import urllib.request
from collections import Counter

BASE = "https://huggingface.co/datasets/AbdomenAtlas/MerlinPlus/resolve/main/"
ARCHIVES = [f"MerlinPlus_part{i:03d}of025_1000cases.tar.gz" for i in range(1, 25)] + \
           ["MerlinPlus_part025of025_1470cases.tar.gz"]
ORGANS = ("adrenal_gland_left.nii.gz", "adrenal_gland_right.nii.gz", "spleen.nii.gz")
TARGET_WORDS = ("adrenal", "spleen", "splenic")
TUMOUR_WORDS = ("lesion", "tumor", "tumour", "mass", "cancer")


def is_tumour(name):
    return any(w in name.lower() for w in TUMOUR_WORDS)


def is_target_tumour(name):
    return is_tumour(name) and any(w in name.lower() for w in TARGET_WORDS)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    counts, kept = Counter(), {}
    done_file = os.path.join(out, "archives_done.txt")
    done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()

    def flush(case, files):
        tumour = [n for n in files if is_tumour(n)]
        if not tumour:
            return
        target = any(is_target_tumour(n) for n in tumour)
        d = os.path.join(out, case, "segmentations")
        os.makedirs(d, exist_ok=True)
        for n, data in files.items():
            if n in tumour or (target and n in ORGANS):
                with open(os.path.join(d, n), "wb") as f:
                    f.write(data)
        kept[case] = sorted(tumour)

    for arc in ARCHIVES:
        if arc in done:
            continue
        case, files = None, {}
        with urllib.request.urlopen(BASE + arc, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                parts = m.name.split("/")
                c, name = parts[0], parts[-1]
                counts[name] += 1
                if c != case:
                    if case:
                        flush(case, files)
                    case, files = c, {}
                if name in ORGANS or is_tumour(name):
                    files[name] = tar.extractfile(m).read()
            if case:
                flush(case, files)
        with open(done_file, "a") as f:
            f.write(arc + "\n")
        json.dump(dict(counts.most_common()), open(os.path.join(out, "file_name_counts.json"), "w"), indent=1)
        n_target = sum(any(is_target_tumour(n) for n in v) for v in kept.values())
        print(f"{arc}: {len(kept)} cases with a tumour file, {n_target} adrenal/spleen", flush=True)
    with open(os.path.join(out, "tumour_cases.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for c, names in sorted(kept.items()):
            w.writerow([c, ";".join(names)])
    print("done", flush=True)


if __name__ == "__main__":
    main()
