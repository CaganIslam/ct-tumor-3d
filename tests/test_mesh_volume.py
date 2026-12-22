import numpy as np

from mask_to_mesh import mask_to_mesh


def test_mesh_keeps_the_mask_volume_of_a_small_sphere(tmp_path):
    spacing = [0.8, 0.8, 2.5]
    shape = (60, 60, 24)
    g = np.indices(shape).astype(float)
    centre = np.array(shape) / 2
    dist = np.sqrt(sum(((g[i] - centre[i]) * spacing[i]) ** 2 for i in range(3)))
    mask = dist <= 12.0  # a lesion of about 7 mL on anisotropic voxels
    mesh = mask_to_mesh(mask, spacing, "lesion", str(tmp_path))
    mask_mm3 = mask.sum() * np.prod(spacing)
    assert abs(mesh.volume - mask_mm3) / mask_mm3 < 0.05
    assert mesh.is_watertight
    assert (tmp_path / "lesion.stl").exists()


def test_structure_cut_by_the_scan_edge_gives_a_closed_mesh(tmp_path):
    spacing = [1.0, 1.0, 3.0]
    shape = (50, 50, 20)
    g = np.indices(shape).astype(float)
    dist = np.sqrt(((g[0] - 25) * 1.0) ** 2 + ((g[1] - 25) * 1.0) ** 2 + ((g[2] - 19) * 3.0) ** 2)
    mask = dist <= 18.0  # a ball whose centre lies on the last slice: half of it is outside the scan
    assert mask[:, :, -1].any()
    mesh = mask_to_mesh(mask, spacing, "organ", str(tmp_path))
    mask_mm3 = mask.sum() * np.prod(spacing)
    assert mesh.is_watertight
    assert mesh.edges_unique_length.max() < 10.0
    assert abs(mesh.volume - mask_mm3) / mask_mm3 < 0.05


def test_large_structure_stays_closed_after_smoothing_and_decimation(tmp_path):
    # Two overlapping ellipsoids on anisotropic voxels: enough triangles to be decimated.
    spacing = [0.75, 0.75, 5.0]
    shape = (200, 160, 30)
    g = np.indices(shape).astype(float)
    mm = [g[i] * spacing[i] for i in range(3)]
    a = ((mm[0] - 60) / 45) ** 2 + ((mm[1] - 60) / 40) ** 2 + ((mm[2] - 70) / 50) ** 2 <= 1
    b = ((mm[0] - 100) / 35) ** 2 + ((mm[1] - 70) / 30) ** 2 + ((mm[2] - 90) / 40) ** 2 <= 1
    mask = a | b
    mesh = mask_to_mesh(mask, spacing, "organ", str(tmp_path))
    mask_mm3 = mask.sum() * np.prod(spacing)
    assert len(mesh.faces) <= 60000
    assert mesh.is_watertight
    assert mesh.edges_unique_length.max() < 25.0
    assert abs(mesh.volume - mask_mm3) / mask_mm3 < 0.01
