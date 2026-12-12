import json
import os

import nibabel as nib
import numpy as np

import prompts as pr
from promptable import PromptableModel
from session import choose_kept_round, review_proposal, run_session


class BallModel(PromptableModel):
    """Toy model: a ball of fixed radius around every positive click, minus balls around negative clicks."""

    name = "ball"

    def __init__(self, shape, r):
        self.shape, self.r, self.initial = shape, r, None

    def set_volume(self, volume):
        self.initial = None
        return 0.0

    def set_initial_mask(self, mask):
        self.initial = mask

    def segment(self, prompts):
        g = np.indices(self.shape)
        mask = np.zeros(self.shape, bool) if self.initial is None else self.initial.copy()
        for p in prompts:
            b = sum((g[i] - p.ijk[i]) ** 2 for i in range(3)) <= self.r ** 2
            mask = mask | b if p.positive else mask & ~b
        return mask, 0.0


def test_loop_stores_every_round_and_stops_at_approval(tmp_path):
    shape = (48, 32, 32)
    g = np.indices(shape)
    target = (abs(g[0] - 24) <= 16) & (abs(g[1] - 16) <= 5) & (abs(g[2] - 16) <= 5)  # elongated box
    rec = run_session(BallModel(shape, 7), target, np.eye(4), 0.001, str(tmp_path), max_rounds=6,
                      approve_dice=0.80, log=lambda s: None)
    rounds = rec["rounds"]
    assert 1 < len(rounds) <= 6
    assert rounds[0]["prompt"]["rule"] == "centre of the largest lesion"
    assert all(r["prompt"]["round"] == r["round"] for r in rounds)
    for r in rounds:  # every round has its mask on disk
        assert os.path.exists(tmp_path / r["mask"])
    kept = nib.load(str(tmp_path / rec["approved"]["mask"]))
    assert abs(pr.dice(np.asanyarray(kept.dataobj) > 0, target) - rec["approved"]["dice"]) < 1e-3
    assert rec["approved"]["accepted"] == (rec["approved"]["dice"] >= 0.80)
    json.dumps(rec)  # the record is plain JSON


def test_loop_marks_not_accepted_at_the_round_limit(tmp_path):
    shape = (40, 40, 40)
    g = np.indices(shape)
    target = sum((g[i] - 20) ** 2 for i in range(3)) <= 15 ** 2
    rec = run_session(BallModel(shape, 3), target, np.eye(4), 0.001, str(tmp_path), max_rounds=2,
                      approve_dice=0.99, log=lambda s: None)
    assert len(rec["rounds"]) == 2 and not rec["approved"]["accepted"]


def test_best_round_is_kept_when_none_is_approved():
    rounds = [{"round": 1, "dice": 0.63, "mask": "round_1.nii.gz"}, {"round": 2, "dice": 0.70, "mask": "round_2.nii.gz"},
              {"round": 3, "dice": 0.61, "mask": "round_3.nii.gz"}]
    assert choose_kept_round(rounds, 0.90)["round"] == 2
    rounds.append({"round": 4, "dice": 0.92, "mask": "round_4.nii.gz"})
    assert choose_kept_round(rounds, 0.90)["round"] == 4


def two_regions(shape=(48, 32, 32)):
    g = np.indices(shape)
    target = sum((g[i] - c) ** 2 for i, c in enumerate((16, 16, 16))) <= 8 ** 2
    false_positive = sum((g[i] - c) ** 2 for i, c in enumerate((40, 16, 16))) <= 3 ** 2
    return target, false_positive


def test_review_keeps_hits_and_rejects_false_positives():
    target, fp = two_regions()
    half = target & (np.indices(target.shape)[0] <= 16)
    kept, decisions = review_proposal(half | fp, target)
    assert np.array_equal(kept, half)
    assert sorted(d["kept"] for d in decisions) == [False, True]


def test_loop_starts_from_the_kept_candidates(tmp_path):
    target, fp = two_regions()
    half = target & (np.indices(target.shape)[0] <= 16)
    rec = run_session(BallModel(target.shape, 8), target, np.eye(4), 0.001, str(tmp_path), max_rounds=4,
                      approve_dice=0.85, log=lambda s: None, proposal=half | fp)
    r0, r1 = rec["rounds"][0], rec["rounds"][1]
    assert r0["round"] == 0 and r0["source"] == "finder" and os.path.exists(tmp_path / "round_0.nii.gz")
    assert r1["prompt"]["positive"] and r1["prompt"]["rule"] == "largest error region"
    assert r1["dice"] > r0["dice"] and rec["finder"] != "none"


def test_good_candidates_are_approved_without_prompts(tmp_path):
    target, fp = two_regions()
    rec = run_session(BallModel(target.shape, 8), target, np.eye(4), 0.001, str(tmp_path),
                      approve_dice=0.90, log=lambda s: None, proposal=target | fp)
    assert [r["round"] for r in rec["rounds"]] == [0]
    assert rec["approved"] == {"round": 0, "mask": "round_0.nii.gz", "dice": 1.0, "accepted": True}
