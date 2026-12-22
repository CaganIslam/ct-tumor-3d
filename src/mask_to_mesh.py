"""Convert segmentation masks to 3D surface models that keep the mask volume.

Usage:
    python src/mask_to_mesh.py <masks> <out_dir> [--sigma auto|<mm>] [--no-volume-match]
                                                 [--organ-alpha 0.45]

<masks> is either
  - a directory of binary NIfTI masks, one structure per file (the output
    format of TotalSegmentator), or
  - a single NIfTI label map with 1 = kidney and 2 = tumor (the label
    convention of KiTS23; label 3, cyst, is not exported).

Every structure is written as a binary STL file; all structures together are
written to all.glb, which the viewer loads. Lesions (names containing tumor,
lesion, cyst, nodule or region) are opaque; organs get the alpha given by --organ-alpha so that
the viewer draws them semi-transparent.

Steps: crop to the mask with a margin (empty voxels are added where the
structure reaches the edge of the scan, so the surface is always closed),
resample to 1 mm isotropic voxels, Gaussian smoothing, marching cubes, Taubin
smoothing, decimation to at most 60,000 triangles.

Two choices keep the volume of the surface close to the volume of the mask:
  - the iso-level of marching cubes is chosen by bisection so that the
    surface encloses the voxel volume of the mask (instead of the fixed 0.5,
    which shrinks small structures after Gaussian smoothing);
  - Taubin smoothing uses nu > lambda, the condition under which it does not
    shrink the mesh.
With --sigma auto the Gaussian width is a tenth of the equivalent diameter of
the structure, between 0.5 and 2.5 mm.

For every structure the script prints the triangle count, the mask volume, the
mesh volume and their difference in percent.
"""
import argparse
import glob
import os

import nibabel as nib
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, zoom as nd_zoom
from skimage import measure

TARGET_SPACING_MM = 1.0
TAUBIN_ITERATIONS = 25
TAUBIN_LAMBDA = 0.5
TAUBIN_NU = 0.53  # nu > lambda: no shrinkage
MAX_TRIANGLES = 60000
MIN_VOXELS = 50
LABELS = [(1, "kidney"), (2, "tumor")]  # label map convention of KiTS23
LESION_WORDS = ("tumor", "lesion", "cyst", "nodule", "region")

COLORS = {  # RGB, matched by substring of the structure name
    "kidney": [230, 120, 120], "tumor": [220, 40, 40], "lesion": [220, 40, 40],
    "cyst": [70, 130, 220], "liver": [180, 120, 90], "spleen": [140, 90, 160],
    "adrenal": [230, 180, 60], "lung": [150, 190, 220], "default": [200, 200, 200],
}


def is_lesion(name):
    return any(w in name for w in LESION_WORDS)


def color_for(name, organ_alpha):
    rgb = next((v for k, v in COLORS.items() if k in name), COLORS["default"])
    alpha = 255 if is_lesion(name) else int(round(255 * organ_alpha))
    return rgb + [alpha]


def enclosed_volume_mm3(verts, faces):
    v = verts[faces]
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)


def surface(field, level):
    verts, faces, _, _ = measure.marching_cubes(field, level=level, spacing=(TARGET_SPACING_MM,) * 3)
    return verts, faces


def level_for_volume(field, target_mm3, steps=14):
    """Iso-level whose marching-cubes surface encloses target_mm3 (bisection)."""
    lo, hi = 0.02, 0.98
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        v, f = surface(field, mid)
        if abs(enclosed_volume_mm3(v, f)) > target_mm3:
            lo = mid  # surface too large: raise the level
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mask_to_mesh(mask, spacing, name, out_dir, sigma="auto", match_volume=True, organ_alpha=0.45):
    """Build, export and return the surface of one binary mask, or None if it is too small."""
    if mask.sum() < MIN_VOXELS:
        return None
    mask_mm3 = float(mask.sum()) * float(np.prod(spacing))
    if sigma == "auto":
        diameter = (6.0 * mask_mm3 / np.pi) ** (1.0 / 3.0)
        sigma_mm = float(np.clip(diameter / 10.0, 0.5, 2.5))
    else:
        sigma_mm = float(sigma)
    margin = int(np.ceil(3 * sigma_mm / min(spacing))) + 3
    idx = np.argwhere(mask)
    lo = idx.min(0) - margin
    hi = idx.max(0) + margin + 1
    clo, chi = np.maximum(lo, 0), np.minimum(hi, mask.shape)
    sub = mask[clo[0]:chi[0], clo[1]:chi[1], clo[2]:chi[2]].astype(np.float32)
    # Where the structure reaches the edge of the scan, pad with empty voxels: the surface is
    # then closed there (a flat cap). An open surface has no defined volume.
    sub = np.pad(sub, [(int(c - l), int(h - c2)) for l, c, c2, h in zip(lo, clo, chi, hi)])
    iso = nd_zoom(sub, tuple(float(s) / TARGET_SPACING_MM for s in spacing), order=1)
    field = gaussian_filter(iso, sigma=sigma_mm / TARGET_SPACING_MM) if sigma_mm > 0 else iso
    level = level_for_volume(field, mask_mm3) if match_volume else 0.5
    verts, faces = surface(field, level)
    verts = verts + np.array(lo) * np.array(spacing)
    # process=False: trimesh would merge the near-duplicate vertices that marching cubes can
    # produce, which leaves degenerate faces; Taubin smoothing then throws those vertices far
    # out (spikes of more than 100 mm) and the mesh is no longer closed.
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    trimesh.smoothing.filter_taubin(mesh, lamb=TAUBIN_LAMBDA, nu=TAUBIN_NU, iterations=TAUBIN_ITERATIONS)
    if len(mesh.faces) > MAX_TRIANGLES:
        import fast_simplification
        v, f = fast_simplification.simplify(
            mesh.vertices.astype("float32"), mesh.faces.astype("int32"),
            target_reduction=float(1 - MAX_TRIANGLES / len(mesh.faces)))
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    if mesh.volume < 0:
        mesh.invert()  # outward normals, positive volume
    mesh.visual.vertex_colors = color_for(name, organ_alpha)
    mesh.export(os.path.join(out_dir, name + ".stl"))
    diff = 100.0 * (mesh.volume - mask_mm3) / mask_mm3
    print(f"{name:28} sigma {sigma_mm:3.1f} mm  level {level:4.2f}  triangles {len(mesh.faces):6}  "
          f"mask {mask_mm3 / 1000:8.2f} mL  mesh {mesh.volume / 1000:8.2f} mL  diff {diff:+5.1f}%")
    return mesh


def load(path):
    img = nib.load(path)
    return np.asanyarray(img.dataobj), [float(s) for s in img.header.get_zooms()[:3]]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("masks")
    p.add_argument("out_dir")
    p.add_argument("--sigma", default="auto", help="Gaussian width in mm, or auto")
    p.add_argument("--no-volume-match", action="store_true", help="use the fixed iso-level 0.5")
    p.add_argument("--organ-alpha", type=float, default=0.45)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    opts = dict(sigma=a.sigma, match_volume=not a.no_volume_match, organ_alpha=a.organ_alpha)
    parts = []
    if os.path.isdir(a.masks):
        for path in sorted(glob.glob(os.path.join(a.masks, "*.nii.gz"))):
            vol, spacing = load(path)
            mesh = mask_to_mesh(vol > 0, spacing, os.path.basename(path).replace(".nii.gz", ""), a.out_dir, **opts)
            if mesh is not None:
                parts.append(mesh)
    else:
        vol, spacing = load(a.masks)
        for label, name in LABELS:
            mesh = mask_to_mesh(vol == label, spacing, name, a.out_dir, **opts)
            if mesh is not None:
                parts.append(mesh)
    if parts:
        scene = trimesh.Scene()
        for i, m in enumerate(parts):
            scene.add_geometry(m, node_name=f"part_{i}")
        scene.export(os.path.join(a.out_dir, "all.glb"))
        print("combined model: all.glb")


if __name__ == "__main__":
    main()
