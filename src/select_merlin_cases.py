"""Select Merlin Plus cases for the target organs and write cases.json.

Usage:
    python src/select_merlin_cases.py --masks <MerlinPlus_dir> --ct <Merlin_ct_dir> \
        --reports reports_final.xlsx [--id-column "study id"] [--text-column findings] \
        [--split-column split] --out-dir <dir>

Not tested on real data yet: the folder layout inside the Merlin Plus archives
and the column names of the Merlin report sheet are assumptions to check on the
server. Lesion and organ masks are found by file name (case-insensitive):
"adrenal" or "spleen" together with "lesion" or "tumor" for lesions, and the
organ names of Merlin Plus (adrenal_gland_left, adrenal_gland_right, spleen)
for the scope.

For every case with a CT scan, the script writes one entry per split
(train/validation/test files) in the format of build_nnunet_dataset.py. The
scope of a case is its target organs; an organ is moved to "ignore_organs"
when the report mentions a lesion there (report_flags.py) but the case has no
lesion mask of that organ. Cases without any target-organ mask whose reports
are negative for both organs are kept as negatives. The CT images and masks
stay where they are; nothing is copied.
"""
import argparse
import glob
import json
import os
import re

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling modules, also under python -I
from report_flags import flag

ORGANS = {"adrenal": ["adrenal_gland_left", "adrenal_gland_right"], "spleen": ["spleen"]}
LESION_RE = {"adrenal": re.compile(r"adrenal.*(lesion|tumou?r)", re.I), "spleen": re.compile(r"(spleen|splenic).*(lesion|tumou?r)", re.I)}


def find_case_files(case_dir):
    files = glob.glob(os.path.join(case_dir, "**", "*.nii*"), recursive=True)
    lesions = {o: [f for f in files if rx.search(os.path.basename(f))] for o, rx in LESION_RE.items()}
    organs = {name: next((f for f in files if os.path.basename(f).split(".")[0].lower() == name), None)
              for names in ORGANS.values() for name in names}
    return lesions, organs


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--masks", required=True)
    p.add_argument("--ct", required=True)
    p.add_argument("--reports", required=True)
    p.add_argument("--id-column", default="study id")
    p.add_argument("--text-column", default="findings")
    p.add_argument("--split-column", default="split")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    import pandas as pd
    df = pd.read_excel(a.reports)
    cols = {c.lower(): c for c in df.columns}
    idc, txc, spc = (cols[a.id_column.lower()], cols[a.text_column.lower()], cols[a.split_column.lower()])
    out = {"train": [], "val": [], "test": []}
    counts = {"lesion_cases": 0, "negatives": 0, "skipped_no_ct": 0, "ignored_organs": 0}
    for _, row in df.iterrows():
        cid = str(row[idc]).strip()
        case_dir = os.path.join(a.masks, cid)
        ct = next(iter(glob.glob(os.path.join(a.ct, cid + "*.nii*"))), None)
        if not os.path.isdir(case_dir):
            continue
        if ct is None:
            counts["skipped_no_ct"] += 1
            continue
        lesions, organ_files = find_case_files(case_dir)
        flags = flag(str(row[txc]))
        has_lesion = {o: bool(lesions[o]) for o in ORGANS}
        if not any(has_lesion.values()) and any(flags[o] == "positive" for o in ORGANS):
            continue  # report mentions a target lesion that has no mask: unusable as a negative
        scope, ignore = [], []
        for o, names in ORGANS.items():
            if not has_lesion[o] and flags[o] == "positive":
                ignore += names
                counts["ignored_organs"] += 1
            else:
                scope += names
        entry = {"id": "merlin_" + cid, "image": ct, "lesion_files": sum(lesions.values(), []),
                 "organ_files": {k: v for k, v in organ_files.items() if v}, "scope": scope,
                 "ignore_organs": ignore, "margin_mm": 10, "report_flags": flags}
        split = str(row[spc]).lower()
        key = "val" if split.startswith("val") else ("test" if split.startswith("test") else "train")
        out[key].append(entry)
        counts["lesion_cases" if any(has_lesion.values()) else "negatives"] += 1
    os.makedirs(a.out_dir, exist_ok=True)
    for k, v in out.items():
        json.dump(v, open(os.path.join(a.out_dir, f"merlin_{k}.json"), "w"), indent=1)
    print(json.dumps({**counts, **{k: len(v) for k, v in out.items()}}))


if __name__ == "__main__":
    main()
