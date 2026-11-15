"""Convert segmentation masks to 3D surface models.

Usage:
    python src/mask_to_mesh.py <masks> <out_dir>

<masks> is either
  - a directory of binary NIfTI masks, one structure per file (the output
    format of TotalSegmentator), or
  - a single NIfTI label map with 1 = kidney and 2 = tumor (the label
    convention of KiTS23; label 3, cyst, is not exported).

Every structure is written as a binary STL file. All structures together are
written to all.glb, which the viewer loads.

Steps: crop to the mask, resample to 1 mm isotropic voxels, Gaussian
smoothing, marching cubes at level 0.5, Taubin smoothing, and decimation to
at most 60,000 triangles.

Known limitation: the Gaussian smoothing shrinks small structures. Check
every exported mesh with mesh_fidelity.py.
"""
import glob
import os
import sys

import nibabel as nib
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, zoom as nd_zoom
from skimage import measure

TARGET_SPACING_MM = 1.0  # isotropic grid used for the surface extraction
SIGMA_MM = 2.5  # width of the Gaussian smoothing
TAUBIN_ITERATIONS = 25
MAX_TRIANGLES = 60000
MIN_VOXELS = 50  # smaller masks are skipped
LABELS = [(1, "kidney"), (2, "tumor")]  # label map convention of KiTS23

# RGBA colors, matched by substring of the structure name.
COLORS = {
    "kidney": [230, 120, 120, 255],
    "tumor": [220, 40, 40, 255],
    "liver": [180, 120, 90, 255],
    "spleen": [140, 90, 160, 255],
    "lung": [150, 190, 220, 255],
    "default": [200, 200, 200, 255],
}


def color_for(name):
    for key, rgba in COLORS.items():
        if key in name:
            return rgba
    return COLORS["default"]


def mask_to_mesh(path, out_dir, label=None, name=None):
    """Build the surface of one structure and write it as STL.

    Returns the mesh, or None if the mask is too small.
    """
    img = nib.load(path)
    volume = np.asanyarray(img.dataobj)
    spacing = img.header.get_zooms()[:3]
    mask = (volume == label) if label is not None else (volume > 0)
    if mask.sum() < MIN_VOXELS:
        return None
    idx = np.argwhere(mask)
    lo, hi = idx.min(0) - 3, idx.max(0) + 4
    lo = np.maximum(lo, 0)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    scale = tuple(float(s) / TARGET_SPACING_MM for s in spacing)
    iso = nd_zoom(sub, scale, order=1)
    smooth = gaussian_filter(iso, sigma=SIGMA_MM)
    verts, faces, _, _ = measure.marching_cubes(
        smooth, level=0.5, spacing=(TARGET_SPACING_MM,) * 3)
    verts = verts + np.array(lo) * np.array(spacing)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    trimesh.smoothing.filter_taubin(mesh, iterations=TAUBIN_ITERATIONS)
    if len(mesh.faces) > MAX_TRIANGLES:
        import fast_simplification
        v, f = fast_simplification.simplify(
            mesh.vertices.astype("float32"), mesh.faces.astype("int32"),
            target_reduction=float(1 - MAX_TRIANGLES / len(mesh.faces)))
        mesh = trimesh.Trimesh(vertices=v, faces=f)
    name = name or os.path.basename(path).replace(".nii.gz", "")
    mesh.visual.vertex_colors = color_for(name)
    mesh.export(os.path.join(out_dir, name + ".stl"))
    print(f"{name:28} triangles {len(mesh.faces):7}  volume {mesh.volume / 1000:8.1f} mL")
    return mesh


def main(source, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    parts = []
    if os.path.isdir(source):
        for path in sorted(glob.glob(os.path.join(source, "*.nii.gz"))):
            mesh = mask_to_mesh(path, out_dir)
            if mesh is not None:
                parts.append(mesh)
    else:
        for label, name in LABELS:
            mesh = mask_to_mesh(source, out_dir, label=label, name=name)
            if mesh is not None:
                parts.append(mesh)
    if parts:
        trimesh.util.concatenate(parts).export(os.path.join(out_dir, "all.glb"))
        print("combined model: all.glb")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
