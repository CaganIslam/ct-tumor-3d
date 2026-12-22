"""Clinician review server: worklist, the finder's proposals, click corrections and the 3D model (#12).

Usage:
    python src/review_server.py --cases out/adrenal_acc --finder out/finder_A --review out/review \
        [--port 8732] [--device auto] [--no-model] [--doctor] [--worklist FILE] [--reviewer NAME]
    scripts/review.sh [--doctor]    starts the server and opens the page


Serves viewer/review.html and a small JSON API on 127.0.0.1. A case folder comes from run_pipeline.py
(manifest.json with the CT, organs/ with the organ masks, models/ with their meshes); the finder folder
from finder.py (<case>_prob.nii.gz, <case>_candidates.json). The clinician keeps or rejects the finder's
candidates, adds or removes regions with clicks (nnInteractive), and accepts the result; the lesion mesh is
then built in scanner coordinates. Every action is logged in <review>/<case>/log.json with its time, so the
number of clicks and the time per case can be reported. --no-model serves the pages without loading
nnInteractive (clicks are refused), which is enough to look at the finder's proposals.

--doctor runs a clinician session (docs/CLINICIAN-SESSION.md): the expert mask, its mesh and every Dice
against it stay on the server (they are still written to the log for the report), --worklist limits and
orders the cases, and the page shows a feedback form whose answers go to <review>/feedback/. NiiVue is
served from viewer/vendor/ so the page works without internet.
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
from measure import axial_long_axis  # noqa: E402
from prompts import Prompt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "viewer", "vendor", "npm")
CASE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
FULL = np.ones((3, 3, 3), dtype=bool)
MIN_SHOWN_ML = 0.1  # candidates smaller than this are noise at the finder's resolution
MIN_KEPT_ML = 0.5  # found candidates from this size on are checked when a case opens
MIDLINE_MM = 10.0  # closer than this to the middle of the scan the page names no side


def read_worklist(path):
    """Case ids in order, one per line; '#' starts a comment."""
    out = []
    for line in open(path):
        cid = line.split("#", 1)[0].strip()
        if cid and cid not in out:
            out.append(cid)
    return out


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 2.0 * int((a & b).sum()) / s if s else 1.0


def side_of(x_mm, ct):
    """"right" or "left" (the patient's) for a scanner x (RAS: larger x is further right), None near the middle.
    The middle of the scan agreed with the kidneys and the adrenal glands in all 52 Adrenal-ACC cases."""
    mid = float((ct.affine @ np.array([(n - 1) / 2.0 for n in ct.shape[:3]] + [1.0]))[0])
    if abs(x_mm - mid) < MIDLINE_MM:
        return None
    return "right" if x_mm > mid else "left"


def z_range_mm(mask, affine):
    """[lowest, highest] scanner z of the slices that contain the mask, or None."""
    ax = int(np.argmax(np.abs(affine[2, :3])))
    hit = np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != ax)))
    if not hit.size:
        return None
    mid = [(n - 1) / 2.0 for n in mask.shape]
    z = []
    for k in (hit[0], hit[-1]):
        v = np.array([*mid, 1.0])
        v[ax] = k
        z.append(float((affine @ v)[2]))
    return [round(min(z), 2), round(max(z), 2)]


class Review:
    """State of the case under review (one at a time; the model holds one CT)."""

    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.model = None
        self.case = None
        self.doctor = bool(getattr(a, "doctor", False))

    def public(self, d):
        """What the page may see: in a clinician session no Dice against the expert mask."""
        if not self.doctor or not isinstance(d, dict):
            return d
        out = {k: v for k, v in d.items() if k != "dice_reference"}
        if isinstance(out.get("accepted"), dict):
            out["accepted"] = self.public(out["accepted"])
        return out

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
        if os.path.exists(p):
            return json.load(open(p))
        return {"case": cid, "reviewer": getattr(self.a, "reviewer", None), "doctor_session": self.doctor,
                "events": [], "accepted": None}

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
        ct = nib.load(self.manifest(cid)["ct"]) if shown else None
        for c in shown:  # where the clinician would look: the target organ region it lies in
            sc = c.get("in_scope") or {}
            best = max(sc, key=sc.get) if sc else None
            c["region"] = best
            c["side"] = side_of(c["centroid_mm"][0], ct) if best != "spleen" else None
            c["preselect"] = bool(c["found"] and c["volume_ml"] >= MIN_KEPT_ML)
        return {"all": len(rec["candidates"]), "shown": shown, "source": rec.get("source")}

    def file_path(self, cid, kind, name):
        if not CASE_RE.match(name):
            raise KeyError(name)
        cdir = self.case_dir(cid)
        if kind == "ct":
            return self.manifest(cid)["ct"]
        if kind == "reference":
            if self.doctor:
                raise KeyError("reference")
            return self.manifest(cid)["expert_mask"]
        if kind == "prob":
            return os.path.join(self.a.finder, f"{cid}_prob.nii.gz")
        if kind == "organ":
            if name == "lesion.stl":  # the expert mask's mesh from run_pipeline.py, not an organ
                raise KeyError(name)
            return os.path.join(cdir, "models", name)
        if kind == "review":
            return os.path.join(self.review_dir(cid), name)
        raise KeyError(kind)

    def worklist(self):
        out = []
        ids = sorted({c for root in self.a.cases for c in os.listdir(root)
                      if os.path.exists(os.path.join(root, c, "manifest.json"))})
        if getattr(self.a, "worklist", None):
            ids = [c for c in read_worklist(self.a.worklist) if c in ids]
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
                "candidates": self.candidates(cid), "organs": organs, "log": self.public(log),
                "has_reference": bool(not self.doctor and man.get("expert_mask") and os.path.exists(man["expert_mask"])),
                "model_ready": self.model is not None}

    # ---------- model ----------
    def load_model(self):
        if self.model is None and not self.a.no_model:
            from promptable import load_model
            self.model = load_model("nninteractive", self.a.device)

    def open_case(self, cid, keep, resume=False):
        """Start or restart the review of a case from the kept candidates (their ranks); resume continues from
        the accepted mask, so that editing a confirmed case keeps the earlier corrections."""
        man = self.manifest(cid)
        ct = nib.load(man["ct"])
        affine = ct.affine
        prob = None
        pp = self.file_path(cid, "prob", "x")
        if os.path.exists(pp):
            prob = np.asanyarray(nib.load(pp).dataobj).astype(np.float32) / 255.0
        initial = np.zeros(ct.shape[:3], dtype=bool)
        cands = (self.candidates(cid) or {"shown": []})["shown"]
        parts = {}  # volume of each proposal as it enters the mask (probability 0.5 and above)
        vox_ml = float(np.prod(ct.header.get_zooms()[:3])) / 1000.0
        if prob is not None and cands:
            cc, n = ndimage.label(prob >= 0.25, structure=FULL)
            if n:
                cents = np.array(ndimage.center_of_mass(np.ones_like(cc), cc, range(1, n + 1)))
                boxes = ndimage.find_objects(cc)
                for c in cands:  # the component whose centre is nearest to the candidate's
                    lab = 1 + int(np.argmin(((cents - np.array(c["centroid_voxel"])) ** 2).sum(1)))
                    box = boxes[lab - 1]
                    part = (cc[box] == lab) & (prob[box] >= 0.5)
                    parts[c["rank"]] = round(float(part.sum()) * vox_ml, 2)
                    if c["rank"] in keep:
                        initial[box] |= part
        log = self.log(cid)
        done = os.path.join(self.review_dir(cid), "accepted.nii.gz")
        resume = bool(resume and log.get("accepted") and os.path.exists(done))
        if resume:
            initial = np.asanyarray(nib.load(done).dataobj) > 0
        if self.model is not None and (self.case is None or self.case["id"] != cid):
            self.model.set_volume(np.asanyarray(ct.dataobj).astype(np.float32))
        if self.model is not None:
            self.model.set_initial_mask(initial if initial.any() else None)
        ref = None
        if man.get("expert_mask") and os.path.exists(man["expert_mask"]):
            ref = np.asanyarray(nib.load(man["expert_mask"]).dataobj) > 0
        # changing the kept proposals restarts the mask but not the timer of the case
        same = self.case is not None and self.case["id"] == cid and not self.case.get("accepted")
        t0 = self.case["t0"] if same else time.time()
        self.case = {"id": cid, "affine": affine, "inv": np.linalg.inv(affine), "shape": ct.shape[:3],
                     "ml": vox_ml, "parts": parts, "prompts": [], "mask": initial,
                     "initial": initial, "keep": sorted(keep), "version": 0, "t0": t0, "ref": ref,
                     "clicks_before": log["accepted"]["clicks"] if resume else 0}
        log["events"].append({"t": round(time.time(), 1), "action": "resume" if resume else "start",
                              "kept_candidates": sorted(keep)})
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
               "clicks": len(c["prompts"]), "long_axis": axial_long_axis(c["mask"], c["affine"]),
               "z_range_mm": z_range_mm(c["mask"], c["affine"]), "parts": c["parts"],
               "points": [{"mm": p.record(c["affine"])["xyz_mm"], "positive": p.positive} for p in c["prompts"]]}
        if c["ref"] is not None:
            out["dice_reference"] = round(dice(c["mask"], c["ref"]), 3)
        return self.public(out)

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

    def build_mesh(self, cid, name):
        """Smooth closed surface of the current mask in scanner coordinates, or None for a mask too small."""
        from mask_to_mesh import mask_to_mesh
        from run_pipeline import to_scanner_frame
        c = self.case
        if c["mask"].sum() < 50:
            return None
        spacing = [float(abs(s)) for s in nib.load(self.manifest(cid)["ct"]).header.get_zooms()[:3]]
        tmp = os.path.join(self.review_dir(cid), "mesh_tmp")
        os.makedirs(tmp, exist_ok=True)
        mesh = to_scanner_frame(mask_to_mesh(c["mask"], spacing, "lesion", tmp), c["affine"], spacing)
        mesh.export(os.path.join(self.review_dir(cid), name))
        shutil.rmtree(tmp, ignore_errors=True)
        return mesh

    def preview(self, cid):
        """3D model of the mask under review; the page asks for it after every change."""
        c = self.case
        if c is None or c["id"] != cid:
            raise ValueError("open the case first")
        return {"version": c["version"], "mesh": "preview.stl" if self.build_mesh(cid, "preview.stl") else None}

    def accept(self, cid):
        c = self.case
        if c is None or c["id"] != cid:
            raise ValueError("open the case first")
        rdir = self.review_dir(cid)
        hdr = nib.Nifti1Header()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(c["mask"].astype(np.uint8), c["affine"], hdr), os.path.join(rdir, "accepted.nii.gz"))
        mesh_info = {"exported": False}
        mesh = self.build_mesh(cid, "lesion.stl")
        if mesh is not None:
            mask_ml = float(c["mask"].sum()) * c["ml"]
            mesh_info = {"exported": True, "file": "lesion.stl", "watertight": bool(mesh.is_watertight),
                         "mesh_ml": round(float(mesh.volume) / 1000.0, 2),
                         "deviation_pct": round(100.0 * (float(mesh.volume) / 1000.0 - mask_ml) / mask_ml, 2)}
        acc = {"t": round(time.time(), 1), "clicks": c["clicks_before"] + len(c["prompts"]),
               "seconds": round(time.time() - c["t0"], 1), "kept_candidates": c["keep"],
               "lesion_ml": round(float(c["mask"].sum()) * c["ml"], 2), "mesh": mesh_info,
               "long_axis": axial_long_axis(c["mask"], c["affine"]),
               "z_range_mm": z_range_mm(c["mask"], c["affine"])}
        if c["ref"] is not None:
            acc["dice_reference"] = round(dice(c["mask"], c["ref"]), 3)
        c["accepted"] = True
        log = self.log(cid)
        log["accepted"] = acc
        log["events"].append({"t": acc["t"], "action": "accept"})
        self.save_log(cid, log)
        return self.public(acc)

    def save_feedback(self, body):
        """Answers of the feedback form, with the cases this reviewer accepted so far."""
        d = os.path.join(self.a.review, "feedback")
        os.makedirs(d, exist_ok=True)
        done = []
        for cid in os.listdir(self.a.review):
            p = os.path.join(self.a.review, cid, "log.json")
            if os.path.exists(p):
                acc = json.load(open(p)).get("accepted")
                if acc:
                    done.append({"case": cid, "clicks": acc["clicks"], "seconds": acc["seconds"]})
        name = time.strftime("%Y%m%d-%H%M%S") + ".json"
        rec = {"t": round(time.time(), 1), "reviewer": getattr(self.a, "reviewer", None), **body,
               "accepted_cases": sorted(done, key=lambda x: x["case"])}
        json.dump(rec, open(os.path.join(d, name), "w"), indent=1)
        return {"saved": name, "accepted_cases": len(done)}


try:  # request bodies; module level so that FastAPI can resolve the annotations
    from pydantic import BaseModel

    class Open(BaseModel):
        keep: list[int] = []
        resume: bool = False

    class Click(BaseModel):
        mm: list[float]
        positive: bool = True

    class Feedback(BaseModel):
        role: str = ""
        years: str = ""
        answers: dict[str, int] = {}
        comments: dict[str, str] = {}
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

    @app.get("/api/config")
    def config():
        return {"doctor": rv.doctor, "reviewer": getattr(a, "reviewer", None), "model_ready": rv.model is not None}

    @app.post("/api/feedback")
    def feedback(body: Feedback):
        if any(not (1 <= v <= 5) for v in body.answers.values()):
            raise HTTPException(400, "answers are 1 to 5")
        return guard(rv.save_feedback, body.model_dump())

    @app.get("/npm/{path:path}")
    def vendor(path: str):
        # NiiVue and its modules, as cdn.jsdelivr.net serves them (their imports point to /npm/...)
        full = os.path.realpath(os.path.join(VENDOR, path))
        if not full.startswith(os.path.realpath(VENDOR) + os.sep) or not os.path.isfile(full):
            raise HTTPException(404, "not vendored")
        return FileResponse(full, media_type="text/javascript; charset=utf-8")

    @app.get("/api/cases")
    def cases():
        return guard(rv.worklist)

    @app.get("/api/case/{cid}")
    def case(cid: str):
        return guard(rv.case_info, cid)

    @app.post("/api/case/{cid}/open")
    def open_(cid: str, body: Open):
        return guard(rv.open_case, cid, set(body.keep), body.resume)

    @app.post("/api/case/{cid}/click")
    def click(cid: str, body: Click):
        if len(body.mm) != 3:
            raise HTTPException(400, "mm needs three numbers")
        return guard(rv.click, cid, body.mm, body.positive)

    @app.post("/api/case/{cid}/undo")
    def undo(cid: str):
        return guard(rv.undo, cid)

    @app.post("/api/case/{cid}/preview")
    def preview(cid: str):
        return guard(rv.preview, cid)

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
    ap.add_argument("--doctor", action="store_true", help="clinician session: hide the expert mask and its Dice")
    ap.add_argument("--worklist", help="file with the case ids to show, in order")
    ap.add_argument("--reviewer", default=None, help="label written to the logs (no names: e.g. radiologist-1)")
    a = ap.parse_args()
    a.cases = [os.path.abspath(c) for c in a.cases if os.path.isdir(c)]
    if a.worklist:
        a.worklist = os.path.abspath(a.worklist)
    for k in ("finder", "review"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    os.makedirs(a.review, exist_ok=True)
    import uvicorn
    app = build_app(a)
    rv = app.state.review
    if not a.no_model:
        print("loading nnInteractive ...", flush=True)
        rv.load_model()
    print(f"review server on http://127.0.0.1:{a.port}" + (" (clinician session)" if a.doctor else ""), flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
