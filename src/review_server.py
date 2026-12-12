"""Clinician review server: worklist, the finder's proposals, click corrections and the 3D model (#12).

Usage:
    python src/review_server.py --cases out/adrenal_acc --finder out/finder_A --review out/review \
        [--port 8732] [--device auto] [--no-model]

Serves viewer/review.html and a small JSON API on 127.0.0.1. A case folder comes from run_pipeline.py
(manifest.json with the CT, organs/ with the organ masks, models/ with their meshes); the finder folder
from finder.py (<case>_prob.nii.gz, <case>_candidates.json). The clinician keeps or rejects the finder's
candidates, adds or removes regions with clicks (nnInteractive), and accepts the result; the lesion mesh is
then built in scanner coordinates. Every action is logged in <review>/<case>/log.json with its time, so the
number of clicks and the time per case can be reported. --no-model serves the pages without loading
nnInteractive (clicks are refused), which is enough to look at the finder's proposals.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import threading
import time

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import Prompt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
FULL = np.ones((3, 3, 3), dtype=bool)
MIN_SHOWN_ML = 0.1  # candidates smaller than this are noise at the finder's resolution
MIN_KEPT_ML = 0.5  # found candidates from this size on are checked when a case opens


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 2.0 * int((a & b).sum()) / s if s else 1.0


class Review:
    """State of the case under review (one at a time; the model holds one CT)."""

    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.model = None
        self.case = None

    # ---------- files ----------
    def case_dir(self, cid):
        if CASE_RE.match(cid):
            for root in self.a.cases:
                if os.path.exists(os.path.join(root, cid, "manifest.json")):
                    return os.path.join(root, cid)
        raise KeyError(cid)

    def manifest(self, cid):
        return json.load(open(os.path.join(self.case_dir(cid), "manifest.json")))

    def review_dir(self, cid):
        d = os.path.join(self.a.review, cid)
        os.makedirs(d, exist_ok=True)
        return d

    def log(self, cid):
        p = os.path.join(self.review_dir(cid), "log.json")
        return json.load(open(p)) if os.path.exists(p) else {"case": cid, "events": [], "accepted": None}

    def save_log(self, cid, log):
        p = os.path.join(self.review_dir(cid), "log.json")
        json.dump(log, open(p + ".tmp", "w"), indent=1)
        os.replace(p + ".tmp", p)

    def candidates(self, cid):
        p = os.path.join(self.a.finder, f"{cid}_candidates.json")
        if not os.path.exists(p):
            return None
        rec = json.load(open(p))
        # only the target regions (adrenal glands, spleen): elsewhere the finder also marks other organs' lesions
        shown = [c for c in rec["candidates"] if c["volume_ml"] >= MIN_SHOWN_ML
                 and max((c.get("in_scope") or {"x": 0}).values()) > 0]
        for c in shown:  # where the clinician would look: the target organ region it lies in
            sc = c.get("in_scope") or {}
            best = max(sc, key=sc.get) if sc else None
            c["region"] = best
            c["preselect"] = bool(c["found"] and c["volume_ml"] >= MIN_KEPT_ML)
        return {"all": len(rec["candidates"]), "shown": shown, "source": rec.get("source")}

    def file_path(self, cid, kind, name):
        if not CASE_RE.match(name):
            raise KeyError(name)
        cdir = self.case_dir(cid)
        if kind == "ct":
            return self.manifest(cid)["ct"]
        if kind == "reference":
            return self.manifest(cid)["expert_mask"]
        if kind == "prob":
            return os.path.join(self.a.finder, f"{cid}_prob.nii.gz")
        if kind == "organ":
            return os.path.join(cdir, "models", name)
        if kind == "review":
            return os.path.join(self.review_dir(cid), name)
        raise KeyError(kind)

    def worklist(self):
        out = []
        ids = sorted({c for root in self.a.cases for c in os.listdir(root)
                      if os.path.exists(os.path.join(root, c, "manifest.json"))})
        for cid in ids:
            c = self.candidates(cid)
            log = self.log(cid) if os.path.exists(os.path.join(self.a.review, cid, "log.json")) else None
            acc = log and log.get("accepted")
            out.append({"case": cid, "finder": c is not None,
                        "found": sum(x["preselect"] for x in c["shown"]) if c else None,
                        "status": "accepted" if acc else ("started" if log and log["events"] else "new"),
                        "clicks": acc["clicks"] if acc else None,
                        "lesion_ml": acc["lesion_ml"] if acc else None})
        return out

    def case_info(self, cid):
        man = self.manifest(cid)
        ct = nib.load(man["ct"])
        mdir = os.path.join(self.case_dir(cid), "models")
        organs = sorted(f for f in os.listdir(mdir) if f.endswith(".stl") and f != "lesion.stl") \
            if os.path.isdir(mdir) else []
        log = self.log(cid)
        return {"case": cid, "dataset": man.get("dataset"), "license": man.get("license"),
                "shape": list(ct.shape[:3]), "spacing": [round(float(s), 3) for s in ct.header.get_zooms()[:3]],
                "candidates": self.candidates(cid), "organs": organs, "log": log,
                "has_reference": bool(man.get("expert_mask") and os.path.exists(man["expert_mask"])),
                "model_ready": self.model is not None}

    # ---------- model ----------
    def load_model(self):
        if self.model is None and not self.a.no_model:
            from promptable import load_model
            self.model = load_model("nninteractive", self.a.device)

    def open_case(self, cid, keep):
        """Start or restart the review of a case from the kept candidates (their ranks)."""
        man = self.manifest(cid)
        ct = nib.load(man["ct"])
        affine = ct.affine
        prob = None
        pp = self.file_path(cid, "prob", "x")
        if os.path.exists(pp):
            prob = np.asanyarray(nib.load(pp).dataobj).astype(np.float32) / 255.0
        initial = np.zeros(ct.shape[:3], dtype=bool)
        cands = (self.candidates(cid) or {"shown": []})["shown"]
        if prob is not None and keep:
            cc, n = ndimage.label(prob >= 0.25, structure=FULL)
            if n:
                cents = np.array(ndimage.center_of_mass(np.ones_like(cc), cc, range(1, n + 1)))
                for c in cands:
                    if c["rank"] in keep:  # the component whose centre is nearest to the candidate's
                        lab = 1 + int(np.argmin(((cents - np.array(c["centroid_voxel"])) ** 2).sum(1)))
                        initial |= (cc == lab) & (prob >= 0.5)
        if self.model is not None and (self.case is None or self.case["id"] != cid):
            self.model.set_volume(np.asanyarray(ct.dataobj).astype(np.float32))
        if self.model is not None:
            self.model.set_initial_mask(initial if initial.any() else None)
        ref = None
        if man.get("expert_mask") and os.path.exists(man["expert_mask"]):
            ref = np.asanyarray(nib.load(man["expert_mask"]).dataobj) > 0
        self.case = {"id": cid, "affine": affine, "inv": np.linalg.inv(affine), "shape": ct.shape[:3],
                     "ml": float(np.prod(ct.header.get_zooms()[:3])) / 1000.0, "prompts": [], "mask": initial,
                     "initial": initial, "keep": sorted(keep), "version": 0, "t0": time.time(), "ref": ref}
        log = self.log(cid)
        log["events"].append({"t": round(time.time(), 1), "action": "start", "kept_candidates": sorted(keep)})
        self.save_log(cid, log)
        return self.publish_mask(cid)

    def publish_mask(self, cid):
        c = self.case
        c["version"] += 1
        name = f"mask_v{c['version']}.nii.gz"
        hdr = nib.Nifti1Header()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(c["mask"].astype(np.uint8), c["affine"], hdr),
                 os.path.join(self.review_dir(cid), name))
        old = os.path.join(self.review_dir(cid), f"mask_v{c['version'] - 2}.nii.gz")
        if os.path.exists(old):
            os.remove(old)
        out = {"mask": name, "version": c["version"], "lesion_ml": round(float(c["mask"].sum()) * c["ml"], 2),
               "clicks": len(c["prompts"])}
        if c["ref"] is not None:
            out["dice_reference"] = round(dice(c["mask"], c["ref"]), 3)
        return out

    def click(self, cid, mm, positive):
        c = self.case
        if c is None or c["id"] != cid:
            raise ValueError("open the case first")
        if self.model is None:
            raise ValueError("the click model is not loaded (server started with --no-model)")
        ijk = np.rint(c["inv"] @ np.array([*mm, 1.0]))[:3].astype(int)
        if np.any(ijk < 0) or np.any(ijk >= np.array(c["shape"])):
            raise ValueError("click outside the scan")
        p = Prompt(round=len(c["prompts"]) + 1, kind="point", ijk=tuple(int(v) for v in ijk), positive=positive,
                   source="clinician")
        c["prompts"].append(p)
        mask, sec = self.model.segment(c["prompts"])
        c["mask"] = mask
        log = self.log(cid)
        log["events"].append({"t": round(time.time(), 1), "action": "click", **p.record(c["affine"]),
                              "model_seconds": round(sec, 2)})
        self.save_log(cid, log)
        return {**self.publish_mask(cid), "model_seconds": round(sec, 2)}

    def undo(self, cid):
        c = self.case
        if c is None or c["id"] != cid or not c["prompts"]:
            raise ValueError("nothing to undo")
        c["prompts"].pop()
        if c["prompts"]:
            c["mask"], _ = self.model.segment(c["prompts"])
        else:
            self.model.set_initial_mask(c["initial"] if c["initial"].any() else None)
            c["mask"] = c["initial"]
        log = self.log(cid)
        log["events"].append({"t": round(time.time(), 1), "action": "undo"})
        self.save_log(cid, log)
        return self.publish_mask(cid)

    def accept(self, cid):
        from mask_to_mesh import mask_to_mesh
        from run_pipeline import to_scanner_frame
        c = self.case
        if c is None or c["id"] != cid:
            raise ValueError("open the case first")
        rdir = self.review_dir(cid)
        hdr = nib.Nifti1Header()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(c["mask"].astype(np.uint8), c["affine"], hdr), os.path.join(rdir, "accepted.nii.gz"))
        spacing = [float(abs(s)) for s in nib.load(self.manifest(cid)["ct"]).header.get_zooms()[:3]]
        mesh_info = {"exported": False}
        if c["mask"].sum() >= 50:
            tmp = os.path.join(rdir, "mesh_tmp")
            os.makedirs(tmp, exist_ok=True)
            mesh = to_scanner_frame(mask_to_mesh(c["mask"], spacing, "lesion", tmp), c["affine"], spacing)
            mesh.export(os.path.join(rdir, "lesion.stl"))
            shutil.rmtree(tmp, ignore_errors=True)
            mask_ml = float(c["mask"].sum()) * c["ml"]
            mesh_info = {"exported": True, "file": "lesion.stl", "watertight": bool(mesh.is_watertight),
                         "mesh_ml": round(float(mesh.volume) / 1000.0, 2),
                         "deviation_pct": round(100.0 * (float(mesh.volume) / 1000.0 - mask_ml) / mask_ml, 2)}
        acc = {"t": round(time.time(), 1), "clicks": len(c["prompts"]),
               "seconds": round(time.time() - c["t0"], 1), "kept_candidates": c["keep"],
               "lesion_ml": round(float(c["mask"].sum()) * c["ml"], 2), "mesh": mesh_info}
        if c["ref"] is not None:
            acc["dice_reference"] = round(dice(c["mask"], c["ref"]), 3)
        log = self.log(cid)
        log["accepted"] = acc
        log["events"].append({"t": acc["t"], "action": "accept"})
        self.save_log(cid, log)
        return acc


try:  # request bodies; module level so that FastAPI can resolve the annotations
    from pydantic import BaseModel

    class Open(BaseModel):
        keep: list[int] = []

    class Click(BaseModel):
        mm: list[float]
        positive: bool = True
except ImportError:  # the review classes above work without the web server packages
    pass


def build_app(a):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse

    rv = Review(a)
    app = FastAPI(title="Lesion review")

    def guard(fn, *args):
        try:
            with rv.lock:
                return fn(*args)
        except KeyError as e:
            raise HTTPException(404, f"not found: {e}") from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/")
    def page():
        return FileResponse(os.path.join(ROOT, "viewer", "review.html"))

    @app.get("/api/cases")
    def cases():
        return guard(rv.worklist)

    @app.get("/api/case/{cid}")
    def case(cid: str):
        return guard(rv.case_info, cid)

    @app.post("/api/case/{cid}/open")
    def open_(cid: str, body: Open):
        return guard(rv.open_case, cid, set(body.keep))

    @app.post("/api/case/{cid}/click")
    def click(cid: str, body: Click):
        if len(body.mm) != 3:
            raise HTTPException(400, "mm needs three numbers")
        return guard(rv.click, cid, body.mm, body.positive)

    @app.post("/api/case/{cid}/undo")
    def undo(cid: str):
        return guard(rv.undo, cid)

    @app.post("/api/case/{cid}/accept")
    def accept(cid: str):
        return guard(rv.accept, cid)

    @app.get("/data/{cid}/{kind}/{name}")
    def data(cid: str, kind: str, name: str):
        path = guard(rv.file_path, cid, kind, name)
        if not os.path.exists(path):
            raise HTTPException(404, "no such file")
        # NiiVue picks the reader from the URL ending; serve gzip NIfTI as bytes, never decoded
        media = "model/stl" if path.endswith(".stl") else "application/octet-stream"
        return FileResponse(path, media_type=media, headers={"Cache-Control": "no-store"})

    app.state.review = rv
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="+", default=["out/adrenal_acc"], help="one or more folders of cases")
    ap.add_argument("--finder", default="out/finder_A")
    ap.add_argument("--review", default="out/review")
    ap.add_argument("--port", type=int, default=8732)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args()
    a.cases = [os.path.abspath(c) for c in a.cases if os.path.isdir(c)]
    for k in ("finder", "review"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    os.makedirs(a.review, exist_ok=True)
    import uvicorn
    app = build_app(a)
    rv = app.state.review
    if not a.no_model:
        print("loading nnInteractive ...", flush=True)
        rv.load_model()
    print(f"review server on http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
