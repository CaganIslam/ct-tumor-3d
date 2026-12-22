"""Lesion size as a radiologist reads it: the longest diameter in an axial slice (RECIST 1.1 long axis).

axial_long_axis(mask, affine) turns the mask to the RAS grid (as nib.as_closest_canonical, so the third
axis runs foot to head), keeps the largest connected region, and measures in every axial slice the largest
distance between two points of the region, edge to edge (each voxel adds its four in-plane corners). The
review page shows this next to the volume; the two end points let the viewer jump to the measured slice.
"""
from __future__ import annotations

import numpy as np
from nibabel.orientations import apply_orientation, inv_ornt_aff, io_orientation
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform

FULL = np.ones((3, 3, 3), dtype=bool)
CORNERS = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])


def largest_region(mask):
    """(largest connected region in the bounding box of mask, lower corner of the box), or (None, None)."""
    span = []
    for ax in range(3):
        hit = np.flatnonzero(np.any(mask, axis=tuple(j for j in range(3) if j != ax)))
        if not hit.size:
            return None, None
        span.append((int(hit[0]), int(hit[-1]) + 1))
    sub = mask[tuple(slice(lo, hi) for lo, hi in span)]
    lab, n = ndimage.label(sub, structure=FULL)
    if n > 1:
        sizes = ndimage.sum(sub, lab, range(1, n + 1))
        sub = lab == 1 + int(np.argmax(sizes))
    return sub, np.array([lo for lo, _ in span])


def axial_long_axis(mask, affine):
    """{"mm": longest axial diameter, "ends_mm": its two end points in scanner mm, "slice": RAS slice index},
    or None for an empty mask."""
    mask = np.asarray(mask, dtype=bool)
    ornt = io_orientation(affine)
    ras = apply_orientation(mask, ornt)
    ras_aff = affine @ inv_ornt_aff(ornt, mask.shape)
    spacing = np.sqrt((ras_aff[:3, :3] ** 2).sum(0))
    region, lo = largest_region(ras)
    if region is None:
        return None
    best, ends = 0.0, None
    for k in range(region.shape[2]):
        sl = region[:, :, k]
        if not sl.any():
            continue
        edge = np.argwhere(sl & ~ndimage.binary_erosion(sl)).astype(float)
        pts = (edge[:, None, :] + CORNERS[None]).reshape(-1, 2) * spacing[:2]
        pts = pts[ConvexHull(pts).vertices]
        d = squareform(pdist(pts))
        i, j = np.unravel_index(int(np.argmax(d)), d.shape)
        if d[i, j] > best:
            best, ends = float(d[i, j]), (pts[i], pts[j], k)
    p, q, k = ends
    mm = [(ras_aff @ np.array([*(e / spacing[:2] + lo[:2]), k + lo[2], 1.0]))[:3] for e in (p, q)]
    return {"mm": round(best, 1), "ends_mm": [[round(float(v), 1) for v in e] for e in mm], "slice": int(k + lo[2])}
