"""Assemble an nnU-Net v2 raw dataset for the region finder.

Usage:
    python src/build_nnunet_dataset.py --cases cases.json --out <nnUNet_raw>/Dataset501_RegionFinder

cases.json is a list of objects, either with one expert label map:
    {"id": "kits_00023", "image": "...ct.nii.gz", "labels": "...expert.nii.gz",
     "lesion_labels": [2, 3], "organs": "<totalsegmentator_dir>",
     "scope": ["kidney_left", "kidney_right"], "ignore_organs": [], "margin_mm": 10}

or with separate binary masks, as written by select_merlin_cases.py:
    {"id": ..., "image": ..., "lesion_files": [...], "organ_files": {"spleen": ...},
     "scope": ["spleen"], "ignore_organs": [], "margin_mm": 10}

Images are linked (not copied) as imagesTr/<id>_0000.nii.gz; label maps are
written with make_finder_labels.py as labelsTr/<id>.nii.gz; dataset.json
declares the labels background (0), region (1) and ignore (2).
"""
import argparse
import json
import os

import nibabel as nib
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling modules, also under python -I
from make_finder_labels import make_labels, make_labels_from_masks


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cases = json.load(open(a.cases))
    os.makedirs(os.path.join(a.out, "imagesTr"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "labelsTr"), exist_ok=True)
    for c in cases:
        if "lesion_files" in c:  # separate binary masks (select_merlin_cases.py)
            out, img = make_labels_from_masks(c["image"], c["lesion_files"], c["organ_files"], c["scope"],
                                              c.get("margin_mm", 10.0), c.get("ignore_organs", []))
        else:  # one expert label map plus TotalSegmentator organ masks
            out, img = make_labels(c["labels"], c["lesion_labels"], c["organs"], c["scope"],
                                   c.get("margin_mm", 10.0), c.get("ignore_organs", []))
        hdr = img.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(out, img.affine, hdr), os.path.join(a.out, "labelsTr", c["id"] + ".nii.gz"))
        link = os.path.join(a.out, "imagesTr", c["id"] + "_0000.nii.gz")
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(c["image"]), link)
        print(c["id"], {"lesion_voxels": int((out == 1).sum()), "ignore_pct": round(100 * float((out == 2).mean()), 1)})
    with open(os.path.join(a.out, "dataset.json"), "w") as f:
        json.dump({"channel_names": {"0": "CT"},
                   "labels": {"background": 0, "region": 1, "ignore": 2},
                   "numTraining": len(cases), "file_ending": ".nii.gz",
                   "name": "RegionFinder", "description": "Any focal lesion as one class; ignore outside the scope"},
                  f, indent=1)
    print("dataset.json written:", len(cases), "cases")


if __name__ == "__main__":
    main()
