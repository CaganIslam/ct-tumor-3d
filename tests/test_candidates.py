import numpy as np

from candidates import find_candidates


def test_a_curved_region_keeps_its_organ_area():
    """The centre of a ring is not in the ring; the region must still be assigned to the organ it lies in."""
    y, x = np.mgrid[:40, :40]
    r = np.hypot(y - 20, x - 20)
    prob = np.zeros((40, 40, 12), np.float32)
    prob[(r > 8) & (r < 12), 3:9] = 0.9
    spleen = np.zeros(prob.shape, bool)
    spleen[:, :20] = True
    c, = find_candidates(prob, [1, 1, 1], np.eye(4), threshold=0.25, min_volume_ml=0, scope={"spleen": spleen})
    assert prob[tuple(int(round(v)) for v in c["centroid_voxel"])] == 0
    assert 0.4 < c["in_scope"]["spleen"] < 0.6
