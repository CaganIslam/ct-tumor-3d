"""Model C's dataset: model A's preprocessed cases plus the Merlin Plus training crops, same plans.

Dataset503_RegionFinderMerlin links every preprocessed case of Dataset501 (no copy) and adds the Merlin
Plus training crops (prep_finder_data.py --dataset merlinplus), turned to RAS and preprocessed with
Dataset501's plans, so normalisation, spacing and network are the same as for model A. A cropped
Merlin image is deleted once its preprocessed copy is written (as in preprocess_finder.py).

Fold splits: Dataset501's folds unchanged; the Merlin cases are assigned to folds by patient (all scans
of a patient in one fold, seeded), so fold 0 trains on A's fold-0 cases plus about 80% of the Merlin
training patients.

Usage (inside the container): python make_dataset_c.py
"""
import csv
import json
import multiprocessing
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_finder import PLANS, canonical, work  # noqa: E402

PRE = Path(os.environ["nnUNet_preprocessed"])
SRC, DST = PRE / "Dataset501_RegionFinder", PRE / "Dataset503_RegionFinderMerlin"
MERLIN = Path.home() / "ct3d" / "data" / "finder" / "merlinplus"
META = Path.home() / "ct3d" / "labels" / "merlinplus" / "merlin_longitudinal_metadata.csv"


def main():
    data = DST / "nnUNetPlans_3d_fullres"
    gt = DST / "gt_segmentations"
    data.mkdir(parents=True, exist_ok=True)
    gt.mkdir(exist_ok=True)
    plans = json.load(open(SRC / f"{PLANS}.json"))
    plans["dataset_name"] = DST.name
    json.dump(plans, open(DST / f"{PLANS}.json", "w"), indent=1)
    if not (DST / "dataset_fingerprint.json").exists():
        os.symlink(SRC / "dataset_fingerprint.json", DST / "dataset_fingerprint.json")
    for f in (SRC / "nnUNetPlans_3d_fullres").iterdir():
        link = data / f.name
        if not link.is_symlink() and not link.exists():
            os.symlink(f, link)
    for f in (SRC / "gt_segmentations").iterdir():
        link = gt / f.name
        if not link.is_symlink() and not link.exists():
            os.symlink(f, link)

    labs = sorted((MERLIN / "labelsTr").glob("*.nii.gz"))
    todo, pairs = [], []
    for lab in labs:
        cid = lab.name[:-len(".nii.gz")]
        img = MERLIN / "imagesTr" / f"{cid}_0000.nii.gz"
        if (data / f"{cid}.pkl").exists():
            continue
        if img.exists():
            pairs.append((str(img), str(lab)))
            todo.append((str(data / cid), str(img), str(lab), DST.name))
    n_total = len(list((SRC / "nnUNetPlans_3d_fullres").glob("*.pkl"))) + len(labs)
    ds = json.load(open(SRC / "dataset.json"))
    ds.update(numTraining=n_total, name="RegionFinderMerlin",
              description="Model C: Dataset501 plus the Merlin Plus training crops; Dataset501 plans")
    json.dump(ds, open(DST / "dataset.json", "w"), indent=1)
    with multiprocessing.get_context("spawn").Pool(10) as pool:
        n = sum(pool.imap_unordered(canonical, pairs, chunksize=4))
    print(f"orientation: {n} of {len(pairs)} Merlin crops turned to RAS", flush=True)
    with multiprocessing.get_context("spawn").Pool(10) as pool:
        for k, img in enumerate(pool.imap_unordered(work, todo), start=1):
            os.remove(img)
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} Merlin crops preprocessed", flush=True)
    for lab in labs:
        shutil.copy(lab, gt / lab.name)

    patient = {r["Encrypted Accession Number"]: r["Patient ID"] for r in csv.DictReader(open(META))}
    merlin_cases = [lab.name[:-len(".nii.gz")] for lab in labs]
    pats = sorted({patient[c[len("merlin_"):]] for c in merlin_cases})
    random.Random(503).shuffle(pats)
    fold_of = {p: i % 5 for i, p in enumerate(pats)}
    splits = json.load(open(SRC / "splits_final.json"))
    out = []
    for k, f in enumerate(splits):
        val_m = [c for c in merlin_cases if fold_of[patient[c[len("merlin_"):]]] == k]
        tr_m = [c for c in merlin_cases if fold_of[patient[c[len("merlin_"):]]] != k]
        out.append({"train": f["train"] + tr_m, "val": f["val"] + val_m})
    json.dump(out, open(DST / "splits_final.json", "w"), indent=1)
    print(f"{DST.name}: {n_total} cases; fold 0 train {len(out[0]['train'])}, val {len(out[0]['val'])}", flush=True)


if __name__ == "__main__":
    main()
