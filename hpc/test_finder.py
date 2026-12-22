"""Run a trained region finder on whole test scans and store lesion-level results, one scan at a time.

For each case: fetch the CT (CancerVerse from Hugging Face into a temporary folder; Adrenal-ACC from the
uploaded copy), turn it to RAS as in training (preprocess_finder.py), run TotalSegmentator (fast) for the
adrenal and spleen masks that define where false positives are counted, run the nnU-Net finder on the whole
region around the adrenal and spleen masks (the box of the dilated masks plus --context-mm, the same kind of organ crop the
finder was trained on; the whole scan when TotalSegmentator finds neither organ), and write one JSON with:
- every candidate (connected component of the foreground probability >= --cand-threshold): highest and
  mean probability, volume, centroid, share of its voxels inside the adrenal scope / spleen scope (organ
  mask dilated by --margin-mm), and its overlap with every reference lesion (voxels, IoU) and with
  lesions of other organs;
- every reference lesion of the target organs (connected component): organ, volume, and the Dice of the
  finder's mask (probability >= 0.5) restricted to the components touching it.
Metrics (FROC with any of the hit rules) are computed afterwards from these files (eval_finder.py).
The temporary CT is removed after each case; nothing but the JSON is kept, unless --save-prob is given:
then the foreground probability is also written as <case>_prob.nii.gz (uint8, 0-255 for 0-1, RAS grid of
the CT, same affine) for the clinician viewer and the zero-click start of the correction loop.

Usage (inside the container): python test_finder.py --set cancerverse --ids FILE --out DIR --model-dir DIR
                              python test_finder.py --set adrenal_acc --out DIR --model-dir DIR
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

HF = "https://huggingface.co/datasets/BodyMaps/CancerVerse/resolve/main/CancerVerse/{}/ct.nii.gz"
CV_LABELS = Path.home() / "ct3d" / "labels" / "CancerVerse"
ACC_DIR = Path.home() / "ct3d" / "data" / "test" / "adrenal_acc"
MERLIN_LABELS = Path.home() / "ct3d" / "labels" / "merlinplus"
CV_ORGANS = ["adrenal_gland", "bladder", "colon", "duodenum", "esophagus", "gallbladder", "kidney", "liver",
             "pancreatic", "prostate", "spleen", "stomach", "uterus"]
TARGET = {"adrenal_gland": "adrenal", "spleen": "spleen"}
SCOPE_TS = {"adrenal": ["adrenal_gland_left", "adrenal_gland_right"], "spleen": ["spleen"]}
FULL = np.ones((3, 3, 3), dtype=bool)


def canonical(path):
    return nib.as_closest_canonical(nib.load(str(path)))


def dilate_mm(mask, spacing, margin):
    if margin <= 0 or not mask.any():
        return mask
    pad = [int(np.ceil(margin / s)) + 1 for s in spacing]
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + np.array(pad) + 1, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    dist = ndimage.distance_transform_edt(~sub, sampling=spacing)
    out = np.zeros_like(mask)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = dist <= margin
    return out


def load_case(name, case, tmp):
    """Return (RAS CT image, {organ: lesion mask} for target organs, other-organ lesion mask)."""
    if name == "cancerverse":
        raw = Path(tmp) / "ct.nii.gz"
        subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "20", "-o", str(raw), HF.format(case)],
                       check=True)
        img = canonical(raw)
        target, other = {}, np.zeros(img.shape[:3], dtype=bool)
        for o in CV_ORGANS:
            p = CV_LABELS / case / "segmentations" / f"{o}_lesion.nii.gz"
            if not p.exists():
                continue
            m = np.asanyarray(canonical(p).dataobj) > 0
            if m.shape != img.shape[:3]:
                raise ValueError(f"{o} mask shape {m.shape} != CT {img.shape}")
            if o in TARGET:
                target[TARGET[o]] = m
            else:
                other |= m
        return img, target, other
    if name == "merlinplus":
        import sys as _s
        _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from merlin_link import merlin_url
        raw = Path(tmp) / "ct.nii.gz"
        r = subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "20", "-o", str(raw), merlin_url(case)],
                           capture_output=True)
        if r.returncode:
            raise RuntimeError(f"Merlin download failed (curl exit {r.returncode})")
        img = canonical(raw)
        target, other = {}, np.zeros(img.shape[:3], dtype=bool)
        for p in (MERLIN_LABELS / case / "segmentations").glob("*_lesion.nii.gz"):
            m = np.asanyarray(canonical(p).dataobj) > 0
            if m.shape != img.shape[:3]:
                raise ValueError("lesion mask shape differs from CT")
            organ = p.name.replace("_lesion.nii.gz", "")
            if organ in ("adrenal", "spleen"):
                target[organ] = m
            else:
                other |= m
        return img, target, other
    img = canonical(ACC_DIR / f"{case}_ct.nii.gz")
    seg = np.asanyarray(canonical(ACC_DIR / f"{case}_seg.nii.gz").dataobj) > 0
    if seg.shape != img.shape[:3]:
        raise ValueError("segmentation shape differs from CT")
    return img, {"adrenal": seg}, np.zeros(seg.shape, dtype=bool)


def scope_masks(img_path, shape, spacing, margin):
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator
    seg = np.asanyarray(totalsegmentator(str(img_path), None, ml=True, fast=True, device="gpu", quiet=True).dataobj)
    if seg.shape != shape:
        raise ValueError("TotalSegmentator output shape differs")
    out = {}
    for organ, names in SCOPE_TS.items():
        ids = [k for k, v in class_map["total"].items() if v in names]
        out[organ] = dilate_mm(np.isin(seg, ids), spacing, margin)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True, choices=["cancerverse", "adrenal_acc", "merlinplus"])
    ap.add_argument("--ids", default=None, help="CancerVerse ids, one per line")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cand-threshold", type=float, default=0.25)
    ap.add_argument("--margin-mm", type=float, default=10.0)
    ap.add_argument("--context-mm", type=float, default=40.0, help="added around the organ box before inference")
    ap.add_argument("--no-mirroring", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-prob", default=None, help="folder for <case>_prob.nii.gz (uint8 probability, RAS)")
    ap.add_argument("--tmp", default=os.path.expanduser("~/ct3d/tmp"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(a.tmp).mkdir(parents=True, exist_ok=True)
    if a.set in ("cancerverse", "merlinplus"):
        cases = Path(a.ids).read_text().split()
    else:
        cases = sorted(p.name[:-len("_ct.nii.gz")] for p in ACC_DIR.glob("*_ct.nii.gz"))
    cases = [c for c in cases if not (out / f"{c}.json").exists()]
    if a.limit:
        cases = cases[:a.limit]
    print(f"{a.set}: {len(cases)} cases to run", flush=True)

    import torch
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not a.no_mirroring,
                                perform_everything_on_device=True, device=torch.device("cuda"), verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(a.model_dir, use_folds=(0,), checkpoint_name=a.checkpoint)

    for case in cases:
        t0 = time.time()
        try:
            with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
                img, target, other = load_case(a.set, case, tmp)
                spacing = [float(s) for s in img.header.get_zooms()[:3]]
                ml = float(np.prod(spacing)) / 1000.0
                ras = Path(tmp) / "case_0000.nii.gz"
                hdr = img.header.copy()
                hdr.set_data_dtype(np.int16)
                hdr.set_slope_inter(1, 0)
                nib.save(nib.Nifti1Image(np.asarray(np.round(np.asanyarray(img.dataobj)), dtype=np.int16),
                                         img.affine, hdr), str(ras))
                scope = scope_masks(ras, img.shape[:3], spacing, a.margin_mm)
                union = np.zeros(img.shape[:3], dtype=bool)
                for m in scope.values():
                    union |= m
                if union.any():
                    pad = [int(np.ceil(a.context_mm / s)) for s in spacing]
                    idx = np.argwhere(union)
                    lo = np.maximum(idx.min(0) - pad, 0)
                    hi = np.minimum(idx.max(0) + np.array(pad) + 1, img.shape[:3])
                else:
                    lo, hi = np.zeros(3, dtype=int), np.array(img.shape[:3])
                box = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
                crop = Path(tmp) / "crop_0000.nii.gz"
                aff = img.affine.copy()
                aff[:3, 3] = img.affine[:3, :3] @ lo + img.affine[:3, 3]
                nib.save(nib.Nifti1Image(np.asarray(nib.load(str(ras)).dataobj[box], dtype=np.int16), aff, hdr),
                         str(crop))
                arr, props = SimpleITKIO().read_images([str(crop)])
                _, probs = predictor.predict_single_npy_array(arr, props, None, None, True)
                pc = np.asarray(probs[1], dtype=np.float32).transpose(2, 1, 0)  # SimpleITK (z,y,x) -> nibabel
                if pc.shape != tuple(int(y - x) for x, y in zip(lo, hi)):
                    raise ValueError(f"probability shape {pc.shape} != crop {tuple(hi - lo)}")
                prob = np.zeros(img.shape[:3], dtype=np.float32)
                prob[box] = pc
            if a.save_prob:
                Path(a.save_prob).mkdir(parents=True, exist_ok=True)
                q = np.asarray(np.round(np.clip(prob, 0, 1) * 255), dtype=np.uint8)
                ph = nib.Nifti1Header()
                ph.set_data_dtype(np.uint8)
                nib.save(nib.Nifti1Image(q, img.affine, ph), str(Path(a.save_prob) / f"{case}_prob.nii.gz"))
            pred = prob >= 0.5
            lesions = []
            les_lab = np.zeros(prob.shape, dtype=np.int32)
            pcc, _ = ndimage.label(pred, structure=FULL)
            for organ, m in target.items():
                cc, n = ndimage.label(m, structure=FULL)
                for i in range(1, n + 1):
                    les = cc == i
                    lid = len(lesions) + 1
                    les_lab[les] = lid
                    touch = np.unique(pcc[les & pred])
                    pm = np.isin(pcc, touch[touch > 0]) if touch.size else np.zeros_like(pred)
                    inter = float((pm & les).sum())
                    dice = 2 * inter / float(pm.sum() + les.sum()) if (pm.sum() + les.sum()) else 0.0
                    lesions.append({"id": lid, "organ": organ, "volume_ml": round(float(les.sum()) * ml, 3),
                                    "dice_finder_mask": round(dice, 4)})
            cands = []
            cc, n = ndimage.label(prob >= a.cand_threshold, structure=FULL)
            for i, sl in enumerate(ndimage.find_objects(cc), start=1):
                comp = cc[sl] == i
                p = prob[sl][comp]
                nvox = float(comp.sum())
                c = np.argwhere(comp).mean(0) + [s.start for s in sl]
                hits = []
                for lid in np.unique(les_lab[sl][comp]):
                    if lid == 0:
                        continue
                    inter = float((les_lab[sl][comp] == lid).sum())
                    lvox = float((les_lab == lid).sum())
                    hits.append({"lesion": int(lid), "overlap_voxels": int(inter),
                                 "iou": round(inter / (lvox + nvox - inter), 4)})
                cands.append({"max_prob": round(float(p.max()), 4), "mean_prob": round(float(p.mean()), 4),
                              "volume_ml": round(nvox * ml, 3),
                              "centroid_voxel": [round(float(x), 1) for x in c],
                              "in_scope": {o: round(float(s[sl][comp].mean()), 3) for o, s in scope.items()},
                              "other_lesion_share": round(float(other[sl][comp].mean()), 3), "hits": hits})
            cands.sort(key=lambda d: -d["max_prob"])
            rec = {"case": case, "set": a.set, "shape": list(img.shape[:3]), "spacing": spacing,
                   "crop_lo": [int(x) for x in lo], "crop_hi": [int(x) for x in hi],
                   "scope_ml": {o: round(float(s.sum()) * ml, 1) for o, s in scope.items()},
                   "lesions": lesions, "candidates": cands, "seconds": round(time.time() - t0, 1)}
            json.dump(rec, open(out / f"{case}.json", "w"), indent=1)
            print(json.dumps({"case": case, "lesions": len(lesions), "candidates": len(cands),
                              "seconds": rec["seconds"]}), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {case}: {e}", flush=True)


if __name__ == "__main__":
    main()
