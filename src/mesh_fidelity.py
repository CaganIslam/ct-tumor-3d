"""Compare the volume enclosed by a mesh with the volume of its mask.

Usage:
    python src/mesh_fidelity.py check <mask.nii.gz> <mesh.stl> [--label N]
    python src/mesh_fidelity.py sweep <mask.nii.gz> [--label N]

check  reports the voxel volume of the mask, the volume enclosed by the
       exported mesh (binary STL) and the difference in percent.
sweep  repeats the surface extraction of mask_to_mesh.py (1 mm isotropic
       resampling, Gaussian smoothing, marching cubes at level 0.5) for
       several smoothing widths and reports the enclosed volume. Taubin
       smoothing and decimation are not repeated here.

--label selects one label of a label map (for example 2 for the tumor in
KiTS23). Without it, every non-zero voxel belongs to the mask.

Each result is printed as one JSON object per line.
"""
import argparse
import json
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, zoom as nd_zoom
from skimage import measure

SIGMAS_MM = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)


def load_mask(path, label=None):
    img = nib.load(path)
    volume = np.asanyarray(img.dataobj)
    spacing = [float(s) for s in img.header.get_zooms()[:3]]
    mask = (volume == label) if label is not None else (volume > 0)
    if not mask.any():
        sys.exit(f"empty mask: {path}")
    return mask, spacing


def mask_volume_ml(mask, spacing):
    return float(mask.sum()) * float(np.prod(spacing)) / 1000.0


def enclosed_volume_ml(v0, v1, v2):
    """Volume of a closed triangle mesh (divergence theorem), in mL for mm input."""
    return float(abs(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0 / 1000.0)


def stl_volume_ml(path):
    """Enclosed volume and triangle count of a binary STL file."""
    with open(path, "rb") as f:
        f.seek(80)
        n = int(np.frombuffer(f.read(4), dtype="<u4")[0])
        rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        tri = np.frombuffer(f.read(n * rec.itemsize), dtype=rec)["v"].astype(np.float64)
    return enclosed_volume_ml(tri[:, 0], tri[:, 1], tri[:, 2]), n


def surface_volume_ml(mask, spacing, sigma_mm, margin=8):
    """Enclosed volume and triangle count of the surface extracted with one smoothing width."""
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    iso = nd_zoom(sub, spacing, order=1)  # 1 mm isotropic grid
    if sigma_mm > 0:
        iso = gaussian_filter(iso, sigma=sigma_mm)
    if iso.max() <= 0.5:
        return 0.0, 0
    verts, faces, _, _ = measure.marching_cubes(iso, level=0.5, spacing=(1.0, 1.0, 1.0))
    v = verts[faces]
    return enclosed_volume_ml(v[:, 0], v[:, 1], v[:, 2]), int(len(faces))


def check(args):
    mask, spacing = load_mask(args.mask, args.label)
    mask_ml = mask_volume_ml(mask, spacing)
    mesh_ml, triangles = stl_volume_ml(args.mesh)
    print(json.dumps({
        "mesh": args.mesh, "triangles": triangles,
        "mask_ml": round(mask_ml, 2), "mesh_ml": round(mesh_ml, 2),
        "diff_pct": round(100.0 * (mesh_ml - mask_ml) / mask_ml, 1)}))


def sweep(args):
    mask, spacing = load_mask(args.mask, args.label)
    mask_ml = mask_volume_ml(mask, spacing)
    diameter = (6.0 * mask_ml * 1000.0 / np.pi) ** (1.0 / 3.0)
    for sigma in SIGMAS_MM:
        mesh_ml, triangles = surface_volume_ml(mask, spacing, sigma)
        print(json.dumps({
            "sigma_mm": sigma, "mask_ml": round(mask_ml, 2), "mesh_ml": round(mesh_ml, 2),
            "diff_pct": round(100.0 * (mesh_ml - mask_ml) / mask_ml, 1),
            "equiv_diameter_mm": round(float(diameter), 1), "triangles": triangles}))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="compare one exported mesh with its mask")
    p_check.add_argument("mask")
    p_check.add_argument("mesh")
    p_check.add_argument("--label", type=int, default=None)
    p_check.set_defaults(func=check)
    p_sweep = sub.add_parser("sweep", help="enclosed volume for several smoothing widths")
    p_sweep.add_argument("mask")
    p_sweep.add_argument("--label", type=int, default=None)
    p_sweep.set_defaults(func=sweep)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
