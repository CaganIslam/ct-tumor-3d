"""Clinician session of the review server: the expert mask stays hidden, the worklist keeps its order, and
the long axis is measured edge to edge in the axial plane whatever the scan orientation."""
import json
import os
import sys
from argparse import Namespace

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from measure import axial_long_axis  # noqa: E402
from review_server import Review, read_worklist, side_of, z_range_mm  # noqa: E402


def make_case(root, cid):
    d = root / "cases" / cid
    (d / "models").mkdir(parents=True)
    aff = np.diag([0.8, 0.8, 2.0, 1.0])
    ct = np.zeros((32, 32, 12), dtype=np.int16)
    ref = np.zeros(ct.shape, dtype=np.uint8)
    ref[8:20, 10:16, 4:8] = 1
    nib.save(nib.Nifti1Image(ct, aff), str(d / "ct.nii.gz"))
    nib.save(nib.Nifti1Image(ref, aff), str(d / "ref.nii.gz"))
    (d / "models" / "liver.stl").write_text("solid x\nendsolid x\n")
    (d / "models" / "lesion.stl").write_text("solid x\nendsolid x\n")
    json.dump({"case": cid, "ct": str(d / "ct.nii.gz"), "expert_mask": str(d / "ref.nii.gz")},
              open(d / "manifest.json", "w"))


@pytest.fixture
def review(tmp_path):
    for cid in ("case_a", "case_b", "case_c"):
        make_case(tmp_path, cid)
    (tmp_path / "list.txt").write_text("# order\ncase_c  # first\n\ncase_a\nmissing_case\n")

    def build(doctor):
        a = Namespace(cases=[str(tmp_path / "cases")], finder=str(tmp_path / "finder"),
                      review=str(tmp_path / ("rd" if doctor else "r")), no_model=True, device="cpu",
                      doctor=doctor, worklist=str(tmp_path / "list.txt") if doctor else None, reviewer="radiologist-1")
        os.makedirs(a.review, exist_ok=True)
        return Review(a)
    return build


def test_worklist_file_sets_order_and_skips_unknown(review, tmp_path):
    assert read_worklist(tmp_path / "list.txt") == ["case_c", "case_a", "missing_case"]
    assert [c["case"] for c in review(True).worklist()] == ["case_c", "case_a"]
    assert [c["case"] for c in review(False).worklist()] == ["case_a", "case_b", "case_c"]


def test_doctor_session_hides_the_expert_mask(review):
    rv = review(True)
    info = rv.case_info("case_a")
    assert info["has_reference"] is False and info["organs"] == ["liver.stl"]
    for kind, name in (("reference", "x"), ("organ", "lesion.stl")):
        with pytest.raises(KeyError):
            rv.file_path("case_a", kind, name)
    out = rv.open_case("case_a", set())
    assert "dice_reference" not in out
    acc = rv.accept("case_a")
    assert "dice_reference" not in acc
    assert "dice_reference" not in rv.case_info("case_a")["log"]["accepted"]
    log = json.load(open(os.path.join(rv.a.review, "case_a", "log.json")))
    assert log["accepted"]["dice_reference"] == 0.0  # kept for the report
    assert log["reviewer"] == "radiologist-1" and log["doctor_session"] is True
    saved = rv.save_feedback({"role": "radiology", "years": "", "answers": {"use": 4}, "comments": {}})
    assert saved["accepted_cases"] == 1


def test_demo_mode_shows_the_reference(review):
    rv = review(False)
    assert rv.case_info("case_a")["has_reference"] is True
    assert rv.open_case("case_a", set())["dice_reference"] == 0.0


@pytest.mark.parametrize("aff", [np.diag([1.0, 1.0, 2.0, 1.0]),
                                 np.array([[-0.8, 0, 0, 100], [0, -0.8, 0, 50], [0, 0, 2.5, -30], [0, 0, 0, 1.0]])])
def test_long_axis_is_edge_to_edge_in_mm(aff):
    m = np.zeros((40, 40, 10), dtype=bool)
    m[5:25, 10:20, 3:6] = True  # 20 x 10 voxels in plane
    m[30:33, 30:33, 3:4] = True  # a smaller second region is ignored
    r = axial_long_axis(m, aff)
    sx = abs(aff[0, 0])
    assert r["mm"] == pytest.approx(np.hypot(20 * sx, 10 * sx), abs=0.05)
    p, q = np.array(r["ends_mm"])
    assert np.linalg.norm(p - q) == pytest.approx(r["mm"], abs=0.1) and p[2] == q[2]


def test_long_axis_when_head_foot_is_the_first_axis():
    aff = np.array([[0, 0, 0.7, 0], [0, 0.7, 0, 0], [3.0, 0, 0, 0], [0, 0, 0, 1.0]])
    m = np.zeros((10, 40, 40), dtype=bool)
    m[3:6, 5:25, 10:20] = True
    assert axial_long_axis(m, aff)["mm"] == pytest.approx(np.hypot(14, 7), abs=0.05)
    assert axial_long_axis(np.zeros_like(m), aff) is None


def test_changing_proposals_keeps_the_case_timer(review):
    rv = review(False)
    rv.open_case("case_a", set())
    rv.case["t0"] -= 30  # 30 s on the case so far
    rv.open_case("case_a", {1})
    assert rv.case["t0"] <= __import__("time").time() - 29
    rv.accept("case_a")
    rv.open_case("case_a", set())  # a new review after accepting starts a new timer
    assert rv.case["t0"] > __import__("time").time() - 5


@pytest.mark.parametrize("flip", [1.0, -1.0])
def test_side_is_the_patients_whatever_the_voxel_order(flip):
    ct = nib.Nifti1Image(np.zeros((101, 101, 5), dtype=np.int16),
                         np.array([[flip, 0, 0, -50 * flip], [0, 1, 0, -50], [0, 0, 5, 0], [0, 0, 0, 1.0]]))
    assert side_of(40.0, ct) == "right" and side_of(-40.0, ct) == "left"  # scanner x grows to the patient's right
    assert side_of(4.0, ct) is None  # too close to the middle to name a side


def test_z_range_covers_the_slices_of_the_mask():
    m = np.zeros((10, 10, 8), dtype=bool)
    assert z_range_mm(m, np.eye(4)) is None
    m[2:4, 2:4, 3:6] = True
    assert z_range_mm(m, np.diag([1.0, 1.0, -2.5, 1.0])) == [-12.5, -7.5]


def test_editing_a_confirmed_case_continues_from_its_mask(review):
    rv = review(False)
    rv.open_case("case_a", set())
    rv.case["mask"] = np.zeros(rv.case["shape"], dtype=bool)
    rv.case["mask"][8:20, 10:16, 4:8] = True
    ml = rv.accept("case_a")["lesion_ml"]
    assert ml > 0 and rv.open_case("case_a", set())["lesion_ml"] == 0  # a plain restart begins empty again
    out = rv.open_case("case_a", set(), resume=True)
    assert out["lesion_ml"] == ml and out["dice_reference"] == 1.0
    assert rv.preview("case_a")["mesh"] == "preview.stl"
    assert os.path.exists(rv.file_path("case_a", "review", "preview.stl"))
