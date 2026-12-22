"""The training labels must lie on the scan even when the mask file stores the body in another direction."""
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hpc"))
from prep_finder_data import mask_like  # noqa: E402


def test_mask_follows_the_orientation_of_the_scan(tmp_path):
    ras = np.zeros((12, 10, 8), dtype=np.uint8)
    ras[2:4, 6:9, 1:3] = 1
    mask = nib.Nifti1Image(ras, np.diag([1.0, 2.0, 3.0, 1.0]))
    nib.save(mask, tmp_path / "mask.nii.gz")
    for codes in ("RAS", "LAS", "LPS", "SAR"):
        turn = nib.orientations.ornt_transform(nib.io_orientation(mask.affine), nib.orientations.axcodes2ornt(codes))
        scan = mask.as_reoriented(turn)
        assert nib.aff2axcodes(scan.affine) == tuple(codes)
        assert np.array_equal(mask_like(tmp_path / "mask.nii.gz", scan), np.asanyarray(scan.dataobj) > 0)
