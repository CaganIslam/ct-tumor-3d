import numpy as np

import prompts as pr


def ball(shape, centre, r):
    g = np.indices(shape)
    return sum((g[i] - centre[i]) ** 2 for i in range(3)) <= r * r


def test_first_prompt_is_inside_the_largest_lesion():
    target = ball((40, 40, 40), (12, 12, 12), 6) | ball((40, 40, 40), (30, 30, 30), 3)
    p = pr.first_prompt(target)
    assert p.positive and p.round == 1
    assert target[p.ijk] and np.linalg.norm(np.subtract(p.ijk, (12, 12, 12))) <= 1


def test_centre_of_a_ring_is_snapped_inside():
    g = np.indices((30, 30, 30))
    d = np.sqrt((g[0] - 15) ** 2 + (g[1] - 15) ** 2)
    ring = (d > 6) & (d < 9) & (abs(g[2] - 15) < 3)
    assert ring[pr.center_point(ring)]


def test_correction_click_is_positive_on_missed_tissue():
    target = ball((40, 40, 40), (20, 20, 20), 8)
    pred = target & (np.indices(target.shape)[0] < 20)
    ijk, positive = pr.correction_click(pred, target)
    assert positive and target[ijk] and not pred[ijk]


def test_correction_click_is_negative_on_extra_tissue():
    target = ball((40, 40, 40), (12, 20, 20), 5)
    pred = target | ball((40, 40, 40), (28, 20, 20), 6)
    ijk, positive = pr.correction_click(pred, target)
    assert not positive and pred[ijk] and not target[ijk]


def test_no_correction_when_masks_agree():
    target = ball((20, 20, 20), (10, 10, 10), 4)
    assert pr.correction_click(target.copy(), target) is None


def test_prompt_record_gives_millimeters():
    p = pr.Prompt(round=1, kind="point", ijk=(1, 2, 3), positive=True)
    rec = p.record(np.diag([2.0, 2.0, 5.0, 1.0]))
    assert rec["ijk"] == [1, 2, 3] and rec["xyz_mm"] == [2.0, 4.0, 15.0]


def test_dice():
    a = np.zeros((4, 4, 4), bool)
    a[:2] = True
    b = np.zeros_like(a)
    b[1:3] = True
    assert pr.dice(a, b) == 0.5 and pr.dice(a, a) == 1.0 and pr.dice(~a & a, ~a & a) == 1.0
