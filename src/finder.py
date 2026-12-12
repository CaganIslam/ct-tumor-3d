"""Region finder on one CT: the nnU-Net model proposes lesion regions around the target organs, no clicks.

Usage:
    python src/finder.py --case-dir out/adrenal_acc/<case> --model-dir <nnU-Net results folder>
        --out <finder dir> [--device auto] [--mirroring]
    python src/finder.py --from-prob <case>_prob.nii.gz --ct <case>_ct.nii.gz --organs <dir> --out <finder dir>

The first form runs the finder as on the GPU server (hpc/test_finder.py): the CT is turned to RAS, the
scope is the adrenal and spleen masks of the case (organs/ in the case folder, from the organ-context step)
dilated by --margin-mm, the finder runs on the scope box plus --context-mm, and the probability map is put
back on the CT grid. The second form takes a probability map computed on the server (uint8 0-255, RAS grid,
hpc/test_finder.py --save-prob) instead of running the model. Both write to --out:
- <case>.nii.gz: finder mask (probability >= 0.5), the round-0 proposal of the correction loop
  (run_pipeline.py --finder-dir);
- <case>_prob.nii.gz: probability as uint8 (0-255), for the viewer;
- <case>_candidates.json: candidates (probability >= --cand-threshold), ranked, with organ and centroid.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
from scipy import ndimage

from candidates import find_candidates

SCOPE = {"adrenal": ["adrenal_gland_left", "adrenal_gland_right"], "spleen": ["spleen"]}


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


def to_ras(arr, affine):
    """Array on a CT grid -> array on the RAS grid of nib.as_closest_canonical."""
    return apply_orientation(arr, ornt_transform(io_orientation(affine), axcodes2ornt("RAS")))


def from_ras(arr, affine):
    """Inverse of to_ras."""
    return apply_orientation(arr, ornt_transform(axcodes2ornt("RAS"), io_orientation(affine)))


def organ_masks(organ_dir, shape):
    out = {}
    for name in sorted(os.listdir(organ_dir)):
        if name.endswith(".nii.gz"):
            m = np.asanyarray(nib.load(os.path.join(organ_dir, name)).dataobj) > 0
            if m.shape == tuple(shape):
                out[name[:-len(".nii.gz")]] = m
    return out


def scope_ras(organs, ct_affine, spacing_ras, margin_mm):
    """{organ group: dilated scope on the RAS grid}."""
    out = {}
    for group, names in SCOPE.items():
        m = None
        for n in names:
            if n in organs:
                m = organs[n] if m is None else (m | organs[n])
        if m is not None:
            out[group] = dilate_mm(to_ras(m, ct_affine), spacing_ras, margin_mm)
    return out


class Finder:
    def __init__(self, model_dir, device="auto", mirroring=False, checkpoint="checkpoint_final.pth"):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        from promptable import pick_device
        dev = pick_device(device)
        self.predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=mirroring,
                                         perform_everything_on_device=dev.type != "cpu", device=dev,
                                         verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        self.predictor.initialize_from_trained_model_folder(model_dir, use_folds=(0,), checkpoint_name=checkpoint)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

    def prob_ras(self, ras_img, scope, context_mm):
        """Foreground probability on the RAS grid, computed on the scope box plus context_mm."""
        from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
        shape = ras_img.shape[:3]
        spacing = [float(s) for s in ras_img.header.get_zooms()[:3]]
        union = np.zeros(shape, dtype=bool)
        for m in scope.values():
            union |= m
        if union.any():
            pad = [int(np.ceil(context_mm / s)) for s in spacing]
            idx = np.argwhere(union)
            lo = np.maximum(idx.min(0) - pad, 0)
            hi = np.minimum(idx.max(0) + np.array(pad) + 1, shape)
        else:
            lo, hi = np.zeros(3, dtype=int), np.array(shape)
        box = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
        hdr = ras_img.header.copy()
        hdr.set_data_dtype(np.int16)
        hdr.set_slope_inter(1, 0)
        aff = ras_img.affine.copy()
        aff[:3, 3] = ras_img.affine[:3, :3] @ lo + ras_img.affine[:3, 3]
        crop = np.asarray(np.round(np.asanyarray(ras_img.dataobj)[box]), dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "crop_0000.nii.gz")
            nib.save(nib.Nifti1Image(crop, aff, hdr), path)
            arr, props = SimpleITKIO().read_images([path])
        _, probs = self.predictor.predict_single_npy_array(arr, props, None, None, True)
        pc = np.asarray(probs[1], dtype=np.float32).transpose(2, 1, 0)  # SimpleITK (z,y,x) -> nibabel
        if pc.shape != tuple(int(y - x) for x, y in zip(lo, hi)):
            raise ValueError(f"probability shape {pc.shape} != crop {tuple(hi - lo)}")
        prob = np.zeros(shape, dtype=np.float32)
        prob[box] = pc
        return prob, [int(x) for x in lo], [int(x) for x in hi]


def write_outputs(case, ct, prob, organs, scope_r, out_dir, cand_threshold, extra):
    os.makedirs(out_dir, exist_ok=True)
    spacing = [float(s) for s in ct.header.get_zooms()[:3]]
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(np.uint8)
    q = np.asarray(np.round(np.clip(prob, 0, 1) * 255), dtype=np.uint8)
    nib.save(nib.Nifti1Image(q, ct.affine, hdr), os.path.join(out_dir, f"{case}_prob.nii.gz"))
    nib.save(nib.Nifti1Image((prob >= 0.5).astype(np.uint8), ct.affine, hdr), os.path.join(out_dir, f"{case}.nii.gz"))
    cands = find_candidates(prob, spacing, ct.affine, threshold=cand_threshold, min_volume_ml=0.0, organs=organs)
    scope_ct = {g: from_ras(m, ct.affine) for g, m in scope_r.items()}
    cc, _ = ndimage.label(prob >= cand_threshold, structure=np.ones((3, 3, 3), dtype=bool))
    for c in cands:
        c["found"] = c["max_prob"] >= 0.5
        v = tuple(int(round(x)) for x in c["centroid_voxel"])
        lab = cc[v] if cc[v] else None
        if lab is not None:
            comp = cc == lab
            c["in_scope"] = {g: round(float(m[comp].mean()), 3) for g, m in scope_ct.items()}
    rec = {"case": case, "model": "region finder A (nnU-Net ResEnc M, fold 0)", "cand_threshold": cand_threshold,
           "score_threshold": 0.5, "candidates": cands, **extra}
    json.dump(rec, open(os.path.join(out_dir, f"{case}_candidates.json"), "w"), indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case-dir", help="case folder of run_pipeline.py (manifest.json, organs/)")
    ap.add_argument("--model-dir", help="nnU-Net results folder of the finder (plans.json, fold_0/)")
    ap.add_argument("--from-prob", help="probability map from the server instead of running the model")
    ap.add_argument("--ct", help="CT for --from-prob (default: the manifest's)")
    ap.add_argument("--organs", help="organ mask folder for --from-prob (default: <case-dir>/organs)")
    ap.add_argument("--case", help="case id (default: from the manifest)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mirroring", action="store_true", help="test-time mirroring (8x slower)")
    ap.add_argument("--margin-mm", type=float, default=10.0)
    ap.add_argument("--context-mm", type=float, default=40.0)
    ap.add_argument("--cand-threshold", type=float, default=0.25)
    a = ap.parse_args()

    man = json.load(open(os.path.join(a.case_dir, "manifest.json"))) if a.case_dir else {}
    case = a.case or man.get("case")
    ct_path = a.ct or man.get("ct")
    organ_dir = a.organs or (os.path.join(a.case_dir, "organs") if a.case_dir else None)
    if not (case and ct_path and organ_dir):
        raise SystemExit("need --case-dir, or --case, --ct and --organs")
    ct = nib.load(ct_path)
    ras = nib.as_closest_canonical(ct)
    organs = organ_masks(organ_dir, ct.shape[:3])
    scope_r = scope_ras(organs, ct.affine, [float(s) for s in ras.header.get_zooms()[:3]], a.margin_mm)
    t = time.perf_counter()
    extra = {}
    if a.from_prob:
        q = nib.load(a.from_prob)
        if q.shape[:3] != ras.shape[:3] or not np.allclose(q.affine, ras.affine, atol=1e-3):
            raise SystemExit(f"{a.from_prob} is not on the RAS grid of the CT")
        prob_r = np.asanyarray(q.dataobj).astype(np.float32) / 255.0
        extra["source"] = "server probability map"
    else:
        finder = Finder(a.model_dir, a.device, a.mirroring)
        prob_r, lo, hi = finder.prob_ras(ras, scope_r, a.context_mm)
        extra.update(source="run on this machine", device=str(finder.predictor.device), mirroring=a.mirroring,
                     crop_lo_ras=lo, crop_hi_ras=hi)
    prob = np.ascontiguousarray(from_ras(prob_r, ct.affine))
    extra["seconds"] = round(time.perf_counter() - t, 1)
    rec = write_outputs(case, ct, prob, organs, scope_r, a.out, a.cand_threshold, extra)
    print(json.dumps({"case": case, "candidates": len(rec["candidates"]),
                      "found": sum(bool(c.get("found")) for c in rec["candidates"]), "seconds": extra["seconds"]}))


if __name__ == "__main__":
    main()
