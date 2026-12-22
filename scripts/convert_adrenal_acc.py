"""Convert downloaded Adrenal-ACC-Ki67-Seg DICOM (CT + SEG) to NIfTI.

The SEG frames reference CT slices by SOPInstanceUID, so the mask is placed slice by slice on the
CT grid; no resampling is involved. Intensities are kept in HU (no windowing or normalisation).

Usage: python scripts/convert_adrenal_acc.py --dicom data/adrenal_acc/dicom --out data/adrenal_acc/nifti
"""
import argparse
import csv
from pathlib import Path

import highdicom as hd
import numpy as np
import pydicom
import SimpleITK as sitk


def convert_case(case_dir: Path, out: Path):
    ct_dir, seg_dir = case_dir / "ct", case_dir / "seg"
    if not ((ct_dir / ".done").exists() and (seg_dir / ".done").exists()):
        return None
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(ct_dir))
    reader.SetFileNames(files)
    ct = reader.Execute()
    uids = [pydicom.dcmread(f, stop_before_pixels=True).SOPInstanceUID for f in files]
    seg_file = sorted(seg_dir.rglob("*.dcm"))[0]
    seg = hd.seg.segread(seg_file)
    referenced = {uid for _, _, uid in seg.get_source_image_uids()}
    mask = np.zeros(sitk.GetArrayFromImage(ct).shape, np.uint8)
    present = [u for u in uids if u in referenced]
    # The SEG files do not flag 'spatial locations preserved', so check it ourselves: every SEG
    # frame must sit exactly at the position of the CT slice it references.
    ct_pos = {u: np.array(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient, float)
              for f, u in zip(files, uids)}
    ds = pydicom.dcmread(seg_file, stop_before_pixels=True)
    worst = 0.0
    for fr in ds.PerFrameFunctionalGroupsSequence:
        deriv = fr.get("DerivationImageSequence", [])
        src = deriv[0].get("SourceImageSequence", []) if len(deriv) else []
        if not len(src):
            raise ValueError("a SEG frame has no source CT reference, so its alignment cannot be checked")
        ref = src[0].ReferencedSOPInstanceUID
        pos = np.array(fr.PlanePositionSequence[0].ImagePositionPatient, float)
        worst = max(worst, float(np.abs(pos - ct_pos[ref]).max()))
    if worst > 0.01:
        raise ValueError(f"SEG frame positions differ from CT slices by up to {worst:.3f} mm")
    pix = seg.get_pixels_by_source_instance(
        source_sop_instance_uids=present, combine_segments=True, assert_missing_frames_are_empty=True,
        ignore_spatial_locations=True,
    )
    index = {u: i for i, u in enumerate(uids)}
    for k, u in enumerate(present):
        mask[index[u]] = (pix[k] > 0).astype(np.uint8)
    seg_img = sitk.GetImageFromArray(mask)
    seg_img.CopyInformation(ct)
    pid = case_dir.name
    sitk.WriteImage(sitk.Cast(ct, sitk.sitkInt16), str(out / f"{pid}_ct.nii.gz"), useCompression=True)
    sitk.WriteImage(seg_img, str(out / f"{pid}_seg.nii.gz"), useCompression=True)
    arr = sitk.GetArrayFromImage(ct)
    sp = ct.GetSpacing()[::-1]  # (z, y, x)
    return {
        "case": pid,
        "shape_zyx": "x".join(map(str, arr.shape)),
        "spacing_zyx_mm": "x".join(f"{s:.2f}" for s in sp),
        "lesion_voxels": int(mask.sum()),
        "lesion_ml": round(float(mask.sum() * np.prod(sp) / 1000.0), 2),
        "lesion_mean_hu": round(float(arr[mask > 0].mean()), 1) if mask.any() else None,
        "slices_with_lesion": int((mask.sum(axis=(1, 2)) > 0).sum()),
        "max_frame_offset_mm": round(worst, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", default="data/adrenal_acc/dicom")
    ap.add_argument("--out", default="data/adrenal_acc/nifti")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_dir in sorted(p for p in Path(args.dicom).iterdir() if p.is_dir()):
        if (out / f"{case_dir.name}_seg.nii.gz").exists():
            continue
        try:
            row = convert_case(case_dir, out)
        except Exception as exc:
            print(f"{case_dir.name}: FAILED {exc}", flush=True)
            continue
        if row:
            rows.append(row)
            print(row, flush=True)
    table = out / "cases.csv"
    old = list(csv.DictReader(open(table))) if table.exists() else []
    rows = old + rows
    if rows:
        with open(table, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
