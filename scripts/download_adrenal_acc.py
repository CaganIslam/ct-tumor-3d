"""Download Adrenal-ACC-Ki67-Seg from The Cancer Imaging Archive (public, CC BY 4.0).

Only the SEG series and the CT series each SEG refers to are downloaded.
Collection DOI: https://doi.org/10.7937/1FPG-VM46

Usage: python scripts/download_adrenal_acc.py --out data/adrenal_acc/dicom [--limit N]
"""
import argparse
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pydicom

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "Adrenal-ACC-Ki67-Seg"


def get_json(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())


def download_series(uid, dest):
    """Download one series as a zip and unpack it into dest. Skips finished series."""
    done = dest / ".done"
    if done.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{API}/getImage?SeriesInstanceUID={uid}", timeout=600) as r:
                data = r.read()
            zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
            done.write_text("ok")
            return
        except Exception as exc:  # network hiccups: retry with backoff
            print(f"  retry {attempt + 1} for {uid}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed to download {uid}")


def referenced_series(seg_dir):
    """Return the SeriesInstanceUID the SEG object was drawn on."""
    for f in sorted(seg_dir.rglob("*.dcm")):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        for item in ds.get("ReferencedSeriesSequence", []):
            return item.SeriesInstanceUID
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/adrenal_acc/dicom")
    ap.add_argument("--limit", type=int, default=0, help="only the first N patients (0 = all)")
    args = ap.parse_args()
    out = Path(args.out)
    series = get_json(f"{API}/getSeries?Collection={COLLECTION}&format=json")
    segs = sorted((s for s in series if s["Modality"] == "SEG"), key=lambda s: s["PatientID"])
    if args.limit:
        segs = segs[: args.limit]
    manifest = []
    for i, seg in enumerate(segs, 1):
        pid = seg["PatientID"]
        seg_dir = out / pid / "seg"
        download_series(seg["SeriesInstanceUID"], seg_dir)
        ct_uid = referenced_series(seg_dir)
        if ct_uid is None:
            print(f"[{i}/{len(segs)}] {pid}: SEG has no referenced series, skipped", flush=True)
            continue
        download_series(ct_uid, out / pid / "ct")
        manifest.append({"patient": pid, "seg_series": seg["SeriesInstanceUID"], "ct_series": ct_uid})
        print(f"[{i}/{len(segs)}] {pid}: done", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"finished: {len(manifest)} patients", flush=True)


if __name__ == "__main__":
    sys.exit(main())
