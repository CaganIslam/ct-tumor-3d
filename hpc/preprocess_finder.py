"""Assemble the region finder's nnU-Net dataset and preprocess it within the 80 GB home quota.

0. Every crop is turned to the same orientation (RAS, nibabel's closest canonical) in place. The
   source datasets store their scans differently (MSWAL LPS, MSD RAS, CancerVerse LAS/LAI, KiTS23 with
   the axes in another order), and nnU-Net neither reorients nor would resample KiTS23 correctly.
1. nnUNet_raw/Dataset501_RegionFinder links the crops of prep_finder_data.py (imagesTr, labelsTr) and
   gets a dataset.json with the labels background (0), region (1) and ignore (2).
2. Fingerprint and plans (nnU-Net's own commands, residual encoder M preset).
3. Preprocessing case by case with nnU-Net's DefaultPreprocessor; as soon as a case is written, its
   cropped image is deleted (it is not needed for training), so the raw crops and nnU-Net's copies never
   have to fit on disk together. Cases that are already preprocessed are skipped.
4. The label maps are copied to gt_segmentations, as nnUNetv2_preprocess does.

Usage (inside the container): python preprocess_finder.py --datasets mswal msd_liver kits23 cancerverse
"""
import argparse
import json
import multiprocessing
import os
import shutil
import subprocess
from pathlib import Path

DATA = Path.home() / "ct3d" / "data" / "finder"
NAME = "Dataset501_RegionFinder"  # --id/--name change it for a test run
PLANS = "nnUNetResEncUNetMPlans"


def canonical(pair):
    """Rewrite an image and its label map in RAS orientation (no resampling, only axis order and flips)."""
    import nibabel as nib
    import numpy as np
    img_p, lab_p = pair
    img, lab = nib.load(img_p), nib.load(lab_p)
    if nib.aff2axcodes(img.affine) == ("R", "A", "S"):
        return 0
    if not np.allclose(img.affine, lab.affine, atol=1e-3) or img.shape != lab.shape:
        raise ValueError(f"image and label differ: {img_p}")
    for src, path, dt in ((img, img_p, np.int16), (lab, lab_p, np.uint8)):
        out = nib.as_closest_canonical(src)
        data = np.asarray(out.dataobj, dtype=dt)
        hdr = out.header.copy()
        hdr.set_data_dtype(dt)
        hdr.set_slope_inter(1, 0)
        tmp = path + ".tmp.nii.gz"
        nib.save(nib.Nifti1Image(data, out.affine, hdr), tmp)
        os.replace(tmp, path)
    return 1


def make_canonical(datasets, limit, nproc):
    pairs = []
    for ds in datasets:
        for lab in sorted((DATA / ds / "labelsTr").glob("*.nii.gz"))[:limit or None]:
            img = DATA / ds / "imagesTr" / f"{lab.name[:-len('.nii.gz')]}_0000.nii.gz"
            if img.exists():
                pairs.append((str(img), str(lab)))
    with multiprocessing.get_context("spawn").Pool(nproc) as pool:
        n = sum(pool.imap_unordered(canonical, pairs, chunksize=4))
    print(f"orientation: {n} of {len(pairs)} cases turned to RAS", flush=True)


def link_dataset(raw, datasets, limit=0):
    d = raw / NAME
    (d / "imagesTr").mkdir(parents=True, exist_ok=True)
    (d / "labelsTr").mkdir(parents=True, exist_ok=True)
    n = 0
    for ds in datasets:
        for lab in sorted((DATA / ds / "labelsTr").glob("*.nii.gz"))[:limit or None]:
            cid = lab.name[:-len(".nii.gz")]
            img = DATA / ds / "imagesTr" / f"{cid}_0000.nii.gz"
            for src, dst in ((lab, d / "labelsTr" / lab.name), (img, d / "imagesTr" / img.name)):
                if not dst.is_symlink():
                    dst.symlink_to(src)
            n += 1
    json.dump({"channel_names": {"0": "CT"}, "labels": {"background": 0, "region": 1, "ignore": 2},
               "numTraining": n, "file_ending": ".nii.gz", "name": "RegionFinder",
               "description": "Any focal lesion as one class; ignore outside the scope (see prep_finder_data.py)"},
              open(d / "dataset.json", "w"), indent=1)
    print(f"{NAME}: {n} cases linked", flush=True)
    return n


def work(args):
    out_trunc, img, lab, name = args
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    pre = Path(os.environ["nnUNet_preprocessed"]) / name
    pm = PlansManager(load_json(str(pre / f"{PLANS}.json")))
    cm = pm.get_configuration("3d_fullres")
    DefaultPreprocessor(verbose=False).run_case_save(out_trunc, [img], lab, pm, cm, load_json(str(pre / "dataset.json")))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("-np", type=int, default=8)
    ap.add_argument("--keep-images", action="store_true", help="do not delete the cropped images")
    ap.add_argument("--id", default="501")
    ap.add_argument("--name", default="RegionFinder")
    ap.add_argument("--limit", type=int, default=0, help="cases per dataset (test runs)")
    a = ap.parse_args()
    global NAME
    NAME = f"Dataset{a.id}_{a.name}"
    raw, pre = Path(os.environ["nnUNet_raw"]), Path(os.environ["nnUNet_preprocessed"])
    make_canonical(a.datasets, a.limit, a.np)
    link_dataset(raw, a.datasets, a.limit)
    if not (pre / NAME / f"{PLANS}.json").exists():
        subprocess.run(["nnUNetv2_extract_fingerprint", "-d", a.id, "-np", str(a.np), "--verify_dataset_integrity"],
                       check=True)
        subprocess.run(["nnUNetv2_plan_experiment", "-d", a.id, "-pl", "nnUNetPlannerResEncM"], check=True)
    plans = json.load(open(pre / NAME / f"{PLANS}.json"))
    out_dir = pre / NAME / plans["configurations"]["3d_fullres"]["data_identifier"]
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(raw / NAME / "dataset.json", pre / NAME / "dataset.json")
    gt = pre / NAME / "gt_segmentations"
    gt.mkdir(exist_ok=True)
    todo = []
    for lab in sorted((raw / NAME / "labelsTr").glob("*.nii.gz")):
        cid = lab.name[:-len(".nii.gz")]
        shutil.copy(lab, gt / lab.name)
        if (out_dir / f"{cid}.pkl").exists() and (out_dir / f"{cid}_seg.b2nd").exists():
            continue
        img = raw / NAME / "imagesTr" / f"{cid}_0000.nii.gz"
        if not img.exists():
            print(f"MISSING image for {cid}", flush=True)
            continue
        todo.append((str(out_dir / cid), str(img), str(lab), NAME))
    print(f"preprocessing {len(todo)} cases into {out_dir}", flush=True)
    done = 0
    with multiprocessing.get_context("spawn").Pool(a.np) as pool:
        for img in pool.imap_unordered(work, todo):
            done += 1
            if not a.keep_images:
                os.remove(os.path.realpath(img))  # the crop behind the link; the link stays
            if done % 50 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} preprocessed", flush=True)


if __name__ == "__main__":
    main()
