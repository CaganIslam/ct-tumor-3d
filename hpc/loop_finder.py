"""Zero-click loop on the test scans: the finder proposes, a simulated clinician corrects with clicks.

Per case, as in test_finder.py: fetch the CT, RAS orientation, TotalSegmentator scope, crop around the
adrenal and spleen masks, run the finder on the crop. Then, for every reference lesion of the target
organs in the crop, two arms with nnInteractive (v1.0 weights, inference package 2.7.0, as in the CMPE 537
project):

- finder first: the finder's mask on this lesion (its components that touch the lesion; empty when the
  finder missed it) is the starting mask with zero clicks. While Dice < --accept, the simulated
  clinician clicks the most interior point of the largest error region (positive on a missed part,
  negative on a false one) and nnInteractive updates the mask, up to --max-clicks clicks.
- click first (no finder): a positive click at the lesion centre, then the same corrections, up to
  --max-clicks clicks in total.

The click rule is the CMPE 537 simulator's correction click. Writes one JSON per case with the Dice after
every step of both arms. The CT is removed after each case.

Usage (inside the container): python loop_finder.py --set cancerverse --ids FILE --model-dir DIR --out DIR
                              python loop_finder.py --set adrenal_acc --main-only --model-dir DIR --out DIR
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_finder import FULL, load_case, scope_masks  # noqa: E402


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def center_point(lesion):
    """Centre of mass, moved to the nearest lesion voxel if it falls outside (CMPE 537 simulator)."""
    c = np.round(ndimage.center_of_mass(lesion)).astype(int)
    if lesion[tuple(c)]:
        return tuple(int(v) for v in c)
    idx = np.argwhere(lesion)
    return tuple(int(v) for v in idx[np.argmin(((idx - c) ** 2).sum(1))])


def correction_click(pred, target):
    """Most interior point of the largest error region; (point, positive) or None (CMPE 537 simulator)."""
    union = pred | target
    if not union.any():
        return None
    idx = np.argwhere(union)
    lo, hi = np.maximum(idx.min(0) - 1, 0), np.minimum(idx.max(0) + 2, union.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, t = pred[box], target[box]
    best = None
    for region, positive in ((t & ~p, True), (p & ~t, False)):
        if not region.any():
            continue
        lab, n = ndimage.label(region, structure=FULL)
        sizes = ndimage.sum(region, lab, index=range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if best is None or sizes[k - 1] > best[0]:
            best = (sizes[k - 1], lab == k, positive)
    if best is None:
        return None
    _, region, positive = best
    dist = ndimage.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1, 1:-1]
    point = np.array(np.unravel_index(int(np.argmax(dist)), region.shape)) + lo
    return tuple(int(v) for v in point), positive


class Interactive:
    """nnInteractive on one crop; arrays in (z, y, x) as in the CMPE 537 wrapper."""

    def __init__(self):
        import torch
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        from nnInteractive.model_management import ensure_model_available
        self.torch = torch
        self.s = nnInteractiveInferenceSession(device=torch.device("cuda"), use_torch_compile=False, verbose=False,
                                               torch_n_threads=8, do_autozoom=True)
        self.s.initialize_from_trained_model_folder(str(ensure_model_available("nnInteractive_v1.0")))

    def set_image(self, ct_xyz):
        zyx = np.ascontiguousarray(ct_xyz.transpose(2, 1, 0)).astype(np.float32)
        self.s.set_image(zyx[None])
        self.target = self.torch.zeros(zyx.shape, dtype=self.torch.uint8)
        self.s.set_target_buffer(self.target)

    def start(self, mask_xyz=None):
        self.s.reset_interactions()
        self.target.zero_()
        if mask_xyz is not None and mask_xyz.any():
            self.s.add_initial_seg_interaction(np.ascontiguousarray(mask_xyz.transpose(2, 1, 0)).astype(np.uint8))

    def click(self, p_xyz, positive):
        self.s.add_point_interaction(tuple(int(v) for v in p_xyz[::-1]), include_interaction=positive)
        return self.target.cpu().numpy().astype(bool).transpose(2, 1, 0)


def run_arm(nni, lesion, start_mask, first_click, accept, max_clicks):
    """Dice after each step; step 0 is the start (finder mask or nothing)."""
    pred = start_mask.copy() if start_mask is not None else np.zeros_like(lesion)
    dices = [round(dice(pred, lesion), 4)] if start_mask is not None else []
    if start_mask is not None and dices[0] >= accept:
        return dices
    nni.start(start_mask)
    for k in range(max_clicks):
        if k == 0 and first_click is not None:
            point, positive = first_click, True
        else:
            c = correction_click(pred, lesion)
            if c is None:
                break
            point, positive = c
        pred = nni.click(point, positive)
        dices.append(round(dice(pred, lesion), 4))
        if dices[-1] >= accept:
            break
    return dices


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True, choices=["cancerverse", "adrenal_acc"])
    ap.add_argument("--ids", default=None)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--main-only", action="store_true", help="only the largest lesion of each scan")
    ap.add_argument("--accept", type=float, default=0.85)
    ap.add_argument("--max-clicks", type=int, default=5)
    ap.add_argument("--margin-mm", type=float, default=10.0)
    ap.add_argument("--context-mm", type=float, default=40.0)
    ap.add_argument("--min-voxels", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tmp", default=os.path.expanduser("~/ct3d/tmp"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(a.tmp).mkdir(parents=True, exist_ok=True)
    if a.set == "cancerverse":
        cases = Path(a.ids).read_text().split()
    else:
        cases = sorted(p.name[:-len("_ct.nii.gz")] for p in (Path.home() / "ct3d/data/test/adrenal_acc").glob("*_ct.nii.gz"))
    cases = [c for c in cases if not (out / f"{c}.json").exists()]
    if a.limit:
        cases = cases[:a.limit]
    print(f"{a.set}: {len(cases)} cases to run", flush=True)

    import torch
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    finder = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                             device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    finder.initialize_from_trained_model_folder(a.model_dir, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    nni = Interactive()

    for case in cases:
        t0 = time.time()
        try:
            with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
                img, target, _ = load_case(a.set, case, tmp)
                spacing = [float(s) for s in img.header.get_zooms()[:3]]
                ct = np.asarray(np.round(np.asanyarray(img.dataobj)), dtype=np.int16)
                hdr = img.header.copy()
                hdr.set_data_dtype(np.int16)
                hdr.set_slope_inter(1, 0)
                ras = Path(tmp) / "case_0000.nii.gz"
                nib.save(nib.Nifti1Image(ct, img.affine, hdr), str(ras))
                scope = scope_masks(ras, ct.shape, spacing, a.margin_mm)
                union = scope["adrenal"] | scope["spleen"]
                if union.any():
                    pad = [int(np.ceil(a.context_mm / s)) for s in spacing]
                    idx = np.argwhere(union)
                    lo = np.maximum(idx.min(0) - pad, 0)
                    hi = np.minimum(idx.max(0) + np.array(pad) + 1, ct.shape)
                else:
                    lo, hi = np.zeros(3, dtype=int), np.array(ct.shape)
                box = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
                aff = img.affine.copy()
                aff[:3, 3] = img.affine[:3, :3] @ lo + img.affine[:3, 3]
                crop = Path(tmp) / "crop_0000.nii.gz"
                nib.save(nib.Nifti1Image(ct[box], aff, hdr), str(crop))
                arr, props = SimpleITKIO().read_images([str(crop)])
                _, probs = finder.predict_single_npy_array(arr, props, None, None, True)
            prob = np.asarray(probs[1], dtype=np.float32).transpose(2, 1, 0)
            pred = prob >= 0.5
            pcc, _ = ndimage.label(pred, structure=FULL)
            nni.set_image(ct[box])
            lesions = []
            for organ, m in target.items():
                cc, n = ndimage.label(m[box], structure=FULL)
                for i in range(1, n + 1):
                    les = cc == i
                    if les.sum() >= a.min_voxels:
                        lesions.append((organ, les))
            if a.main_only and lesions:
                lesions = [max(lesions, key=lambda t: t[1].sum())]
            ml = float(np.prod(spacing)) / 1000.0
            rows = []
            for organ, les in lesions:
                touch = np.unique(pcc[les & pred])
                fmask = np.isin(pcc, touch[touch > 0]) if touch.size else np.zeros_like(les)
                ff = run_arm(nni, les, fmask, None, a.accept, a.max_clicks)
                cf = run_arm(nni, les, None, center_point(les), a.accept, a.max_clicks)
                rows.append({"organ": organ, "volume_ml": round(float(les.sum()) * ml, 3),
                             "finder_first": ff, "click_first": cf})
            rec = {"case": case, "set": a.set, "accept": a.accept, "lesions": rows,
                   "seconds": round(time.time() - t0, 1)}
            json.dump(rec, open(out / f"{case}.json", "w"), indent=1)
            print(json.dumps({"case": case, "lesions": len(rows), "seconds": rec["seconds"],
                              "finder_first_clicks": [len(r["finder_first"]) - 1 for r in rows],
                              "click_first_clicks": [len(r["click_first"]) for r in rows]}), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {case}: {e}", flush=True)


if __name__ == "__main__":
    main()
