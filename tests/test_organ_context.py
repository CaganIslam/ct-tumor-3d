import nibabel as nib
import numpy as np

from organ_context import relations


def save(path, mask, spacing):
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), np.diag([*spacing, 1.0])), str(path))


def test_overlap_and_distance_in_millimeters(tmp_path):
    spacing = (1.0, 1.0, 5.0)
    shape = (40, 40, 12)
    lesion = np.zeros(shape, bool)
    lesion[10:20, 10:20, 4:6] = True            # 10 x 10 x 2 voxels = 1.0 mL
    touching = np.zeros(shape, bool)
    touching[15:30, 10:20, 4:6] = True          # shares half of the lesion
    far = np.zeros(shape, bool)
    far[10:20, 10:20, 9:11] = True              # three empty slices between: 4 slice steps = 20 mm
    save(tmp_path / "organ_a.nii.gz", touching, spacing)
    save(tmp_path / "organ_b.nii.gz", far, spacing)
    rel = {r["organ"]: r for r in relations(lesion, str(tmp_path), spacing)}
    assert rel["organ_a"]["distance_mm"] == 0.0 and rel["organ_a"]["overlap_pct"] == 50.0
    assert rel["organ_a"]["overlap_ml"] == 0.5
    assert rel["organ_b"]["overlap_ml"] == 0.0 and rel["organ_b"]["distance_mm"] == 20.0
