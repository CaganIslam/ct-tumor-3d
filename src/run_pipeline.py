"""Run cases end to end in batch mode (FR-10): organ context, correction loop, 3D models.

Usage:
    python src/run_pipeline.py --data data/adrenal_acc/nifti --out out/adrenal_acc \
        [--steps organs,session,relations,models] [--cases ID ...] [--max-cases N]
        [--model nninteractive] [--device auto] [--totalseg PATH] [--finder-dir DIR]

The data folder holds <case>_ct.nii.gz (Hounsfield units) and <case>_seg.nii.gz
(expert lesion mask) per case. With --finder-dir, <case>.nii.gz in that folder
is the binary mask of the region finder's candidates on the CT grid; the loop
then starts from the candidates the simulated clinician keeps (round 0).
Without it the loop starts from the first click. Every case gets a folder in --out with a JSON
manifest that links its parts; finished steps are skipped, so a run can be
stopped and resumed. --max-cases stops after that many cases with new work,
which lets a shell loop restart the process and free GPU memory. The exit code
is 3 when no case had anything left to do.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

import nibabel as nib
import numpy as np

STEPS = ["organs", "session", "relations", "models"]
DATASETS = {  # what the manifest says about the source of a case
    "adrenal_acc": {"dataset": "Adrenal-ACC-Ki67-Seg", "license": "CC BY 4.0",
                    "source": "https://doi.org/10.7937/1FPG-VM46"},
}


def log(obj):
    print(json.dumps(obj), flush=True)


def load_manifest(case_dir: str) -> dict:
    path = os.path.join(case_dir, "manifest.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def save_manifest(case_dir: str, man: dict):
    tmp = os.path.join(case_dir, "manifest.json.tmp")
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1)
    os.replace(tmp, os.path.join(case_dir, "manifest.json"))


def step_organs(man, case_dir, a):
    from organ_context import ORGANS, run_totalsegmentator

    t = time.perf_counter()
    tmp = os.path.join(case_dir, "organs.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    run_totalsegmentator(man["ct"], tmp, a.totalseg, a.device_organs, ORGANS)
    final = os.path.join(case_dir, "organs")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    man["organ_context"] = {"tool": "TotalSegmentator 2.18.0 (task total, roi_subset)", "dir": "organs",
                            "organs": ORGANS, "seconds": round(time.perf_counter() - t, 1)}


def step_session(man, case_dir, a, model_box):
    from session import run_session

    ct = nib.load(man["ct"])
    target = np.asanyarray(nib.load(man["expert_mask"]).dataobj) > 0
    volume = np.asanyarray(ct.dataobj).astype(np.float32)
    if model_box.get("model") is None:
        from promptable import load_model
        model_box["model"] = load_model(a.model, a.device)
    model = model_box["model"]
    set_s = model.set_volume(volume)
    voxel_ml = float(np.prod(ct.header.get_zooms()[:3])) / 1000.0
    proposal, finder_file = None, os.path.join(a.finder_dir, man["case"] + ".nii.gz") if a.finder_dir else ""
    if finder_file and os.path.exists(finder_file):
        proposal = np.asanyarray(nib.load(finder_file).dataobj) > 0
        if proposal.shape != target.shape:
            raise ValueError(f"finder mask {proposal.shape} is not on the CT grid {target.shape}")
    rec = run_session(model, target, ct.affine, voxel_ml, os.path.join(case_dir, "rounds"),
                      max_rounds=a.max_rounds, approve_dice=a.approve_dice,
                      log=lambda s: print(s, flush=True), proposal=proposal)
    if proposal is not None:
        rec["finder_mask"] = os.path.abspath(finder_file)
    rec["rounds_dir"] = "rounds"
    rec["set_volume_seconds"] = round(set_s, 2)
    man["session"] = rec


def approved_mask(man, case_dir):
    s = man["session"]
    img = nib.load(os.path.join(case_dir, s["rounds_dir"], s["approved"]["mask"]))
    return np.asanyarray(img.dataobj) > 0, [float(z) for z in img.header.get_zooms()[:3]]


def step_relations(man, case_dir, a):
    from organ_context import relations

    lesion, spacing = approved_mask(man, case_dir)
    rel = relations(lesion, os.path.join(case_dir, man["organ_context"]["dir"]), spacing)
    near = min((r for r in rel if r["distance_mm"] is not None),
               key=lambda r: (r["distance_mm"], -r["overlap_pct"]), default=None)
    man["organ_context"]["relations"] = rel
    man["organ_context"]["touching"] = [r["organ"] for r in rel if r["distance_mm"] == 0.0]
    man["organ_context"]["nearest_organ"] = near["organ"] if near else None
    man["organ_context"]["nearest_distance_mm"] = near["distance_mm"] if near else None


def to_scanner_frame(mesh, affine: np.ndarray, spacing):
    """Move a mesh from voxel indices times spacing to scanner coordinates (RAS, mm)."""
    idx = np.asarray(mesh.vertices) / np.asarray(spacing, float)
    mesh.vertices = idx @ affine[:3, :3].T + affine[:3, 3]
    if mesh.volume < 0:  # the affine may mirror the axes; keep the normals outward
        mesh.invert()
    return mesh


def step_models(man, case_dir, a):
    import trimesh

    from mask_to_mesh import mask_to_mesh

    out = os.path.join(case_dir, "models")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    lesion, spacing = approved_mask(man, case_dir)
    affine = nib.load(man["ct"]).affine
    parts, stats = [], []
    items = [("lesion", lesion, spacing)]
    for f in sorted(glob.glob(os.path.join(case_dir, man["organ_context"]["dir"], "*.nii.gz"))):
        img = nib.load(f)
        items.append((os.path.basename(f)[:-7], np.asanyarray(img.dataobj) > 0,
                      [float(z) for z in img.header.get_zooms()[:3]]))
    for name, mask, sp in items:
        mesh = mask_to_mesh(mask, sp, name, out)
        if mesh is None:
            stats.append({"name": name, "exported": False, "reason": "fewer than 50 voxels"})
            continue
        mesh = to_scanner_frame(mesh, affine, sp)
        mesh.export(os.path.join(out, name + ".stl"))
        mask_ml = float(mask.sum()) * float(np.prod(sp)) / 1000.0
        mesh_ml = float(mesh.volume) / 1000.0
        stats.append({"name": name, "exported": True, "file": name + ".stl", "triangles": int(len(mesh.faces)),
                      "watertight": bool(mesh.is_watertight),
                      "longest_edge_mm": round(float(mesh.edges_unique_length.max()), 1),
                      "mask_ml": round(mask_ml, 2), "mesh_ml": round(mesh_ml, 2),
                      "deviation_pct": round(100.0 * (mesh_ml - mask_ml) / mask_ml, 2)})
        parts.append(mesh)
    scene = trimesh.Scene()
    for i, m in enumerate(parts):
        scene.add_geometry(m, node_name=f"part_{i}")
    scene.export(os.path.join(out, "all.glb"))
    lesion_stat = stats[0]
    man["models"] = {"dir": "models", "scene": "models/all.glb", "frame": "scanner RAS, mm", "structures": stats,
                     "lesion_deviation_pct": lesion_stat.get("deviation_pct"),
                     "lesion_within_5pct": (lesion_stat.get("exported", False)
                                            and abs(lesion_stat["deviation_pct"]) <= 5.0),
                     "all_watertight": all(x.get("watertight", False) for x in stats if x.get("exported"))}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", default=",".join(STEPS))
    p.add_argument("--cases", nargs="*")
    p.add_argument("--max-cases", type=int, default=0)
    p.add_argument("--redo", default="", help="comma-separated steps to run again even if done")
    p.add_argument("--model", default="nninteractive")
    p.add_argument("--device", default="auto", help="device of the promptable model")
    p.add_argument("--device-organs", default="auto", help="device of TotalSegmentator (gpu, mps, cpu)")
    p.add_argument("--totalseg", default="", help="TotalSegmentator command (default: $TOTALSEG or this environment's)")
    p.add_argument("--finder-dir", default="",
                   help="folder with <case>.nii.gz candidate masks of the region finder (round 0); optional")
    p.add_argument("--max-rounds", type=int, default=5)
    p.add_argument("--approve-dice", type=float, default=0.90)
    a = p.parse_args()
    steps = [s for s in STEPS if s in a.steps.split(",")]
    key = os.path.basename(os.path.normpath(os.path.dirname(os.path.normpath(a.data))))
    info = DATASETS.get(key, {"dataset": key, "license": "see the dataset", "source": ""})
    cases = sorted(os.path.basename(f)[:-len("_ct.nii.gz")] for f in glob.glob(os.path.join(a.data, "*_ct.nii.gz")))
    if a.cases:
        cases = [c for c in cases if c in set(a.cases)]
    model_box, done = {}, 0
    for case in cases:
        case_dir = os.path.join(a.out, case)
        os.makedirs(case_dir, exist_ok=True)
        man = load_manifest(case_dir) or {**info, "case": case,
                                          "ct": os.path.abspath(os.path.join(a.data, case + "_ct.nii.gz")),
                                          "expert_mask": os.path.abspath(os.path.join(a.data, case + "_seg.nii.gz"))}
        redo = set(a.redo.split(",")) - {""}
        if redo & set(man.get("steps_done", [])):
            man["steps_done"] = [s for s in man["steps_done"] if s not in redo]
        todo = [s for s in steps if s not in man.get("steps_done", [])]
        need = {"relations": ["organs", "session"], "models": ["organs", "session"]}
        todo = [s for s in todo if all(r in man.get("steps_done", []) or r in todo for r in need.get(s, []))]
        if not todo:
            continue
        for s in todo:
            t = time.perf_counter()
            try:
                if s == "organs":
                    step_organs(man, case_dir, a)
                elif s == "session":
                    step_session(man, case_dir, a, model_box)
                elif s == "relations":
                    step_relations(man, case_dir, a)
                elif s == "models":
                    step_models(man, case_dir, a)
            except Exception as e:  # keep going with the other cases; the step stays open
                log({"event": "error", "case": case, "step": s, "error": f"{type(e).__name__}: {e}"})
                break
            man.setdefault("steps_done", []).append(s)
            save_manifest(case_dir, man)
            log({"event": "step", "case": case, "step": s, "seconds": round(time.perf_counter() - t, 1)})
        done += 1
        if a.max_cases and done >= a.max_cases:
            return 0
    return 0 if done else 3


if __name__ == "__main__":
    sys.exit(main())
