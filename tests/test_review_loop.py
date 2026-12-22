"""The click comparison of src/review_loop.py with a toy click model: no network, no GPU."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from prompts import first_prompt  # noqa: E402
from review_loop import arm  # noqa: E402


class HalfThenAll:
    """The first click gives the lower half of the target, the second click all of it."""

    def __init__(self, target):
        self.target, self.initial = target, "not set"

    def set_initial_mask(self, mask):
        self.initial = mask

    def segment(self, prompts):
        out = self.target.copy()
        if len(prompts) == 1:
            out[10:] = False
        return out, 0.0


def cube():
    t = np.zeros((20, 20, 20), dtype=bool)
    t[5:15, 5:15, 5:15] = True
    return t


def test_a_good_suggestion_needs_no_click():
    t = cube()
    model = HalfThenAll(t)
    assert arm(model, t, t.copy(), None, 0.85, 5)[0] == [1.0]
    assert model.initial == "not set"  # the click model was not used


def test_clicks_go_on_until_the_outline_is_ready():
    t = cube()
    small = t.copy()
    small[8:] = False
    out = arm(HalfThenAll(t), t, small, None, 0.85, 5)[0]
    assert len(out) == 3 and out[0] < 0.85 and out[-1] == 1.0  # the start, then two clicks
    assert len(arm(HalfThenAll(t), t, None, first_prompt(t), 0.85, 5)[0]) == 2  # an empty scan has no start value
    assert len(arm(HalfThenAll(t), t, None, first_prompt(t), 0.85, 1)[0]) == 1  # and stops at the limit
