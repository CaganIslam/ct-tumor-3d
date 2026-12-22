"""Download, crop and label the training scans of the region finder, one case at a time.

For every case the scan and its expert labels are fetched into a temporary folder, the scope
(the organs in which the dataset labels every lesion, dilated by --margin-mm) is built from the
expert organ label or from TotalSegmentator (fast model), and the training label map is written
with the scope rule: 0 background inside the scope, 1 lesion, 2 ignore. The scan and the label map
are then cropped to the box around everything that is not ignore, saved, and the temporary copy is
removed. Already prepared cases are skipped, so the job can be stopped and started again.

Usage (inside the container, venv active):
    python prep_finder_data.py --dataset mswal --out ~/ct3d/data/finder [--limit 5]
    python prep_finder_data.py --dataset msd_liver --src ~/ct3d/tmp/Task03_Liver --out ...

Writes <out>/<dataset>/imagesTr/<id>_0000.nii.gz, labelsTr/<id>.nii.gz and cases.csv
(one row per case: shape before and after the crop, bytes, lesion voxels, seconds).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nibabel as nib
import numpy as np
from scipy import ndimage

BACKGROUND, LESION, IGNORE = 0, 1, 2
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

# TotalSegmentator "total" class names of the scope organs. CancerVerse labels lesions in 13 organs; the
# scope is kept to the two target organs so that the crops (and nnU-Net's copies) fit the 80 GB quota.
# Lesions of any organ count as lesions inside the crop.
CV_SCOPE = ["adrenal_gland_right", "adrenal_gland_left", "spleen"]
LUNGS = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right",
         "lung_lower_lobe_right"]
CV_LESIONS = ["adrenal_gland", "bladder", "colon", "duodenum", "esophagus", "gallbladder", "kidney", "liver",
              "pancreatic", "prostate", "spleen", "stomach", "uterus"]

# per dataset: lesion label values, and the scope from the expert label (values) or TotalSegmentator (names)
DATASETS = {
    "mswal": dict(lesion=[1, 2, 3, 4, 5, 6, 7], scope_ts=["liver", "kidney_left", "kidney_right", "gallbladder",
                                                         "pancreas"]),
    "msd_liver": dict(lesion=[2], scope_gt=[1, 2]),
    "msd_pancreas": dict(lesion=[2], scope_gt=[1, 2]),
    "msd_hepaticvessel": dict(lesion=[2], scope_ts=["liver"]),
    "msd_colon": dict(lesion=[1], scope_ts=["colon"]),
    "msd_lung": dict(lesion=[1], scope_ts=LUNGS),
    "kits23": dict(lesion=[2, 3], scope_gt=[1, 2, 3]),
    "cancerverse": dict(lesion=None, scope_ts=CV_SCOPE),
    # Merlin Plus: radiologist lesion masks, AI organ masks (used as the scope); CT via ~/.merlin_link
    "merlinplus": dict(lesion=None, scope_files=["adrenal_gland_left", "adrenal_gland_right", "spleen"]),
}
MERLIN_LABELS = Path.home() / "ct3d" / "labels" / "merlinplus"
FIELDS = ["id", "dataset", "shape_full", "shape_crop", "spacing", "mb_full", "mb_crop", "lesion_voxels",
          "scope_source", "seconds"]


def fetch(url, dst):
    subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "20", "-o", str(dst), url], check=True)


def list_cases(name, src, ids_file):
    """(case id, {'image': url-or-path, 'label': url-or-path or list of urls})"""
    if name == "mswal":
        d = json.load(urllib.request.urlopen(HF.format(repo="zhaodongwu/MSWAL", path="dataset.json")))
        for e in d["training"]:
            img, lab = e["image"].lstrip("./"), e["label"].lstrip("./")
            yield Path(lab).name.replace(".nii.gz", ""), {
                "image": HF.format(repo="zhaodongwu/MSWAL", path=img),
                "label": HF.format(repo="zhaodongwu/MSWAL", path=lab)}
    elif name.startswith("msd_"):
        src = Path(src)
        for lab in sorted((src / "labelsTr").glob("*.nii.gz")):
            if lab.name.startswith("._"):
                continue
            yield f"{name}_{lab.name.replace('.nii.gz', '')}", {"image": src / "imagesTr" / lab.name, "label": lab}
    elif name == "kits23":
        for lab in sorted(Path(src).glob("case_*/segmentation.nii.gz")):
            cid = lab.parent.name
            yield f"kits23_{cid}", {
                "image": HF.format(repo="neheller/KiTS-Challenge-Imaging", path=f"images/{cid}.nii.gz"), "label": lab}
    elif name == "merlinplus":
        for case in Path(ids_file).read_text().split():
            seg = MERLIN_LABELS / case / "segmentations"
            yield f"merlin_{case}", {"image": f"merlin:{case}", "label": sorted(seg.glob("*_lesion.nii.gz")),
                                     "scope": [seg / f"{o}.nii.gz" for o in DATASETS["merlinplus"]["scope_files"]]}
    elif name == "cancerverse":
        for cv in Path(ids_file).read_text().split():
            yield f"cv_{cv}", {
                "image": HF.format(repo="BodyMaps/CancerVerse", path=f"CancerVerse/{cv}/ct.nii.gz"),
                "label": [Path(src) / cv / "segmentations" / f"{o}_lesion.nii.gz" for o in CV_LESIONS]}


def local(x, tmp, stem):
    """Fetch a URL into tmp; local paths are used in place; "merlin:<case>" uses the private link."""
    if isinstance(x, Path):
        return x
    dst = Path(tmp) / f"{stem}.nii.gz"
    if x.startswith("merlin:"):
        from merlin_link import merlin_url
        r = subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "20", "-o", str(dst),
                            merlin_url(x.split(":", 1)[1])], capture_output=True)
        if r.returncode:
            raise RuntimeError(f"Merlin download failed (curl exit {r.returncode})")  # no URL in the message
        return dst
    fetch(x, dst)
    return dst


def mask_like(path, img):
    """A binary mask file in the voxel order of the image: axes are swapped and flipped when the two files
    store the body in different directions."""
    m = nib.load(str(path))
    turn = nib.orientations.ornt_transform(nib.io_orientation(m.affine), nib.io_orientation(img.affine))
    return nib.orientations.apply_orientation(np.asanyarray(m.dataobj), turn) > 0


def dilate_mm(mask, spacing, margin_mm):
    if margin_mm <= 0 or not mask.any():
        return mask
    pad = [int(np.ceil(margin_mm / s)) + 1 for s in spacing]
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + np.array(pad) + 1, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    dist = ndimage.distance_transform_edt(~sub, sampling=spacing)
    out = np.zeros_like(mask)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = dist <= margin_mm
    return out


def ts_organs(img_path, names):
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator
    seg = totalsegmentator(str(img_path), None, ml=True, fast=True, device="gpu", quiet=True)
    seg = np.asanyarray(seg.dataobj)
    ids = [k for k, v in class_map["total"].items() if v in names]
    return np.isin(seg, ids)


def crop_box(scope, lesion):
    """Box around the scope and the whole of every lesion that touches it (a lesion bulging out of an
    organ is kept in full); lesions elsewhere in the scan do not widen the box."""
    keep = scope.copy()
    if lesion.any():
        cc, _ = ndimage.label(lesion)
        touching = np.unique(cc[scope & lesion])
        keep |= np.isin(cc, touching[touching > 0])
    idx = np.argwhere(keep)
    return idx.min(0), idx.max(0) + 1


def prepare(name, cid, srcs, out, margin, tmp_root):
    t0 = time.time()
    cfg = DATASETS[name]
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        img_path = local(srcs["image"], tmp, "image")
        img = nib.load(str(img_path))
        spacing = [float(s) for s in img.header.get_zooms()[:3]]
        if isinstance(srcs["label"], list):  # one binary mask per organ (CancerVerse)
            lesion = np.zeros(img.shape[:3], dtype=bool)
            for p in srcs["label"]:
                if p.exists():
                    m = mask_like(p, img)
                    if m.shape == lesion.shape:
                        lesion |= m
            gt = None
        else:
            gt = np.asanyarray(nib.load(str(local(srcs["label"], tmp, "label"))).dataobj)
            if gt.shape != img.shape[:3]:
                raise ValueError(f"label shape {gt.shape} != image {img.shape}")
            lesion = np.isin(gt, cfg["lesion"])
        if "scope_files" in cfg:
            scope = np.zeros(img.shape[:3], dtype=bool)
            for p in srcs["scope"]:
                if p.exists():
                    m = mask_like(p, img)
                    if m.shape == scope.shape:
                        scope |= m
            source = "merlinplus_organ_masks"
        elif "scope_gt" in cfg:
            scope, source = np.isin(gt, cfg["scope_gt"]), "expert"
        else:
            scope, source = ts_organs(img_path, cfg["scope_ts"]), "totalsegmentator"
        scope = dilate_mm(scope, spacing, margin)
        lab = np.full(img.shape[:3], IGNORE, dtype=np.uint8)
        lab[scope] = BACKGROUND
        lab[lesion] = LESION
        if not scope.any():
            raise ValueError("empty scope")
        lo, hi = crop_box(scope, lesion)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        data = np.asanyarray(img.dataobj)[sl]
        aff = img.affine.copy()
        aff[:3, 3] = img.affine[:3, :3] @ lo + img.affine[:3, 3]
        dst_img = out / "imagesTr" / f"{cid}_0000.nii.gz"
        dst_lab = out / "labelsTr" / f"{cid}.nii.gz"
        for arr, dst, dt in ((np.round(data), dst_img, np.int16), (lab[sl], dst_lab, np.uint8)):
            hdr = img.header.copy()
            hdr.set_data_dtype(dt)
            hdr.set_slope_inter(1, 0)
            nib.save(nib.Nifti1Image(np.asarray(arr, dtype=dt), aff, hdr), str(dst))
        mb_full = (img_path.stat().st_size if img_path.exists() else 0) / 1e6
        if isinstance(srcs["image"], Path) and str(srcs["image"]).startswith(str(tmp_root)):
            srcs["image"].unlink()  # extracted archive member: remove once cropped
            if not isinstance(srcs["label"], list) and isinstance(srcs["label"], Path):
                srcs["label"].unlink()
    return {"id": cid, "dataset": name, "shape_full": "x".join(map(str, img.shape[:3])),
            "shape_crop": "x".join(map(str, data.shape)), "spacing": "x".join(f"{s:.2f}" for s in spacing),
            "mb_full": round(mb_full, 1),
            "mb_crop": round((dst_img.stat().st_size + dst_lab.stat().st_size) / 1e6, 1),
            "lesion_voxels": int(lesion[sl].sum()), "scope_source": source, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=None, help="extracted archive or label folder (MSD, KiTS23, CancerVerse)")
    ap.add_argument("--ids", default=None, help="CancerVerse ids, one per line")
    ap.add_argument("--tmp", default=os.path.expanduser("~/ct3d/tmp"))
    ap.add_argument("--margin-mm", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).expanduser() / a.dataset
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    Path(a.tmp).mkdir(parents=True, exist_ok=True)
    log = out / "cases.csv"
    done = {r["id"] for r in csv.DictReader(open(log))} if log.exists() else set()
    if not log.exists():
        with open(log, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    todo = [(c, s) for c, s in list_cases(a.dataset, a.src, a.ids) if c not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.dataset}: {len(done)} done, {len(todo)} to do", flush=True)
    fails = 0
    for cid, srcs in todo:
        try:
            info = prepare(a.dataset, cid, srcs, out, a.margin_mm, a.tmp)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"FAIL {cid}: {e}", flush=True)
            continue
        with open(log, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(info)
        print(json.dumps(info), flush=True)
    print(f"{a.dataset}: finished, {fails} failed", flush=True)


if __name__ == "__main__":
    main()
