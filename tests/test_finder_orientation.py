"""Orientation round trip of the region finder (finder.py) without the model."""
import nibabel as nib
import numpy as np

from finder import from_ras, scope_ras, to_ras


def _img(affine):
    rng = np.random.default_rng(0)
    return nib.Nifti1Image(rng.integers(-100, 100, (6, 7, 8)).astype(np.int16), affine)


def test_to_ras_matches_closest_canonical_and_inverts():
    lps_permuted = np.array([[0, 0, -2.0, 10], [-1.0, 0, 0, 20], [0, 1.5, 0, 30], [0, 0, 0, 1]])
    for affine in (np.diag([1.0, 1.0, 2.5, 1]), np.diag([-0.8, -0.8, 3.0, 1]), lps_permuted):
        img = _img(affine)
        data = np.asanyarray(img.dataobj)
        ras = nib.as_closest_canonical(img)
        assert np.array_equal(to_ras(data, affine), np.asanyarray(ras.dataobj))
        assert np.array_equal(from_ras(to_ras(data, affine), affine), data)


def test_scope_is_dilated_on_ras_grid():
    affine = np.diag([-1.0, -1.0, 2.0, 1])
    organ = np.zeros((20, 20, 10), dtype=bool)
    organ[10, 10, 5] = True
    scope = scope_ras({"spleen": organ}, affine, [1.0, 1.0, 2.0], margin_mm=3.0)
    assert set(scope) == {"spleen"}
    m = from_ras(scope["spleen"], affine)
    assert m[10, 10, 5] and m[13, 10, 5] and not m[14, 10, 5] and m[10, 10, 6] and not m[10, 10, 7]
