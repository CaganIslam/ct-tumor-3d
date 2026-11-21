import numpy as np
import trimesh

from run_pipeline import to_scanner_frame


def test_scanner_frame_keeps_volume_and_outward_normals():
    spacing = [0.7, 0.7, 5.0]
    affine = np.array([[-0.7, 0, 0, 120.0], [0, -0.7, 0, 90.0], [0, 0, 5.0, -300.0], [0, 0, 0, 1]])
    box = trimesh.creation.box(extents=(14.0, 7.0, 25.0))  # in voxel index x spacing units
    box.apply_translation((50.0, 40.0, 100.0))
    vol = box.volume
    moved = to_scanner_frame(box.copy(), affine, spacing)
    assert abs(moved.volume - vol) < 1e-6 * vol and moved.volume > 0
    # the box centre goes where the affine sends its voxel index
    idx = np.array([50.0, 40.0, 100.0]) / np.array(spacing)
    expected = affine[:3, :3] @ idx + affine[:3, 3]
    assert np.allclose(moved.bounds.mean(axis=0), expected)
