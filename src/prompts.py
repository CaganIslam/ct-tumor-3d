"""Prompts and the simulated clinician.

A prompt is what the clinician gives the promptable model: a positive click on
missed lesion tissue or a negative click on wrongly included tissue. The
simulated clinician places them from the expert mask of the dataset, which
stands in for the clinician's judgment:

- first prompt: a click at the centre of the main lesion (its centre of mass,
  moved to the nearest lesion voxel when the centre falls outside);
- every next prompt: a click at the most interior point of the largest error
  region, positive on missed tissue, negative on extra tissue.

Both rules are deterministic, so a run gives the same prompts every time.
Arrays are in the voxel order of the NIfTI file (i, j, k).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Prompt:
    round: int
    kind: str  # "point"
    ijk: tuple[int, int, int]
    positive: bool
    source: str = "simulator"
    rule: str = ""

    def record(self, affine: np.ndarray | None = None) -> dict:
        """JSON record; with the affine of the image, the click is also given in millimeters."""
        r = asdict(self)
        r["ijk"] = [int(v) for v in self.ijk]
        if affine is not None:
            xyz = affine @ np.array([*self.ijk, 1.0])
            r["xyz_mm"] = [round(float(v), 2) for v in xyz[:3]]
        return r


def lesion_components(mask: np.ndarray, min_voxels: int = 10) -> list[np.ndarray]:
    """Connected lesions of a binary mask (26-connectivity), largest first."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    comps = [lab == i for i in range(1, n + 1)]
    comps = [c for c in comps if c.sum() >= min_voxels]
    return sorted(comps, key=lambda c: -int(c.sum()))


def _bbox(mask: np.ndarray, margin: int = 1):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def _snap_inside(lesion: np.ndarray, point) -> tuple[int, int, int]:
    """The point itself if it lies in the lesion, else the nearest lesion voxel."""
    p = tuple(int(round(v)) for v in point)
    p = tuple(min(max(v, 0), s - 1) for v, s in zip(p, lesion.shape))
    if lesion[p]:
        return p
    box = _bbox(lesion | _point_mask(lesion.shape, p), margin=1)
    sub = lesion[box]
    _, idx = ndimage.distance_transform_edt(~sub, return_indices=True)
    q = tuple(v - b.start for v, b in zip(p, box))
    return tuple(int(idx[d][q]) + box[d].start for d in range(3))


def _point_mask(shape, p) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[p] = True
    return m


def center_point(lesion: np.ndarray) -> tuple[int, int, int]:
    """Centre of mass of the lesion, snapped inside."""
    return _snap_inside(lesion, ndimage.center_of_mass(lesion))


def first_prompt(target: np.ndarray) -> Prompt:
    """The first click of the simulated clinician: the centre of the largest lesion."""
    lesions = lesion_components(target)
    if not lesions:
        raise ValueError("the expert mask has no lesion")
    return Prompt(round=1, kind="point", ijk=center_point(lesions[0]), positive=True,
                  rule="centre of the largest lesion")


def correction_click(pred: np.ndarray, target: np.ndarray):
    """The most interior point of the largest error region and whether the click is positive.

    Returns None when prediction and target agree. Work is done inside the bounding
    box of prediction and target, which gives the same result as the full volume.
    """
    union = pred | target
    if not union.any():
        return None
    box = _bbox(union, margin=1)
    p, t = pred[box], target[box]
    fn, fp = t & ~p, p & ~t
    best = None
    for err, positive in ((fn, True), (fp, False)):
        if not err.any():
            continue
        lab, n = ndimage.label(err, structure=np.ones((3, 3, 3), bool))
        sizes = ndimage.sum(err, lab, range(1, n + 1))
        k = int(np.argmax(sizes))
        if best is None or sizes[k] > best[0]:
            best = (sizes[k], lab == k + 1, positive)
    if best is None:
        return None
    _, region, positive = best
    edt = ndimage.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1, 1:-1]
    q = np.unravel_index(int(np.argmax(edt)), edt.shape)
    return tuple(int(v) + b.start for v, b in zip(q, box)), positive


def dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice overlap; 1.0 when both masks are empty."""
    s = int(pred.sum()) + int(target.sum())
    return 1.0 if s == 0 else 2.0 * int((pred & target).sum()) / s
