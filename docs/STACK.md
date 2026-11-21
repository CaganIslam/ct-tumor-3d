# Stack & providers

> The internal stack plus every external provider/dependency: role, tier, env var(s),
> data sent, data residency, cost, and link.
> Doubles as the privacy / data-flow map: **check this before sending confidential data
> to any provider.**

## Stack

- language / runtime: Python 3.11
- libraries: nibabel, NumPy, SciPy, scikit-image, trimesh, fast-simplification;
  SimpleITK, pydicom and highdicom for the DICOM of Adrenal-ACC-Ki67-Seg; pytest
  (versions in `requirements.txt`)
- promptable model: nnInteractive 2.7.0 with the v1.0 weights (PyTorch 2.15 on
  Apple MPS; operations missing on MPS fall back to the CPU)
- organ segmentation: TotalSegmentator 2.18.0 (nnU-Net, PyTorch), installed in
  its own environment and called from the command line
- viewer: one static HTML page with three.js 0.160
- datastore: none; files in a folder per case
- hosting: none; everything runs locally

Ready automatic lesion models: the `liver_lesions`, `lung_nodules` and
`kidney_cysts` tasks of TotalSegmentator, whose weights download on first use
(about 230 MB and 765 MB for the first two).

Planned: the region finder with nnU-Net v2 (Apache-2.0), trained on a GPU
server; LesionLocator and ULS+ as further promptable models for the correction
step. The nnInteractive code is Apache-2.0 and its weights CC BY-NC-SA 4.0. The LesionLocator code is GPL-3.0 and its weights CC BY-NC-SA
4.0; the ULS+ weights are marked non-commercial on Hugging Face. Training data
licenses are listed in [research/02-data-inventory.md](research/02-data-inventory.md).

## External providers

No provider needs an account or a key.

| Provider | Role | Tier/plan | Env var(s) | Data sent | Residency | Cost | Link |
|---|---|---|---|---|---|---|---|
| TotalSegmentator | organ masks; runs locally, downloads its model weights on first use | open source (Apache 2.0) | none | anonymous usage statistics by default (see its documentation to turn them off); no image data | local | free | https://github.com/wasserth/TotalSegmentator |
| jsDelivr | serves three.js to the viewer page | public CDN | none | the request of the browser for the library; no model data | - | free | https://www.jsdelivr.com |
| KiTS23 | CT volumes and expert masks of the prototype | CC BY-NC-SA | none | nothing; download only | local copy | free | https://github.com/neheller/kits23 |
| The Cancer Imaging Archive | Adrenal-ACC-Ki67-Seg CT and expert masks (batch run) | CC BY 4.0 | none | nothing; download only through the public NBIA API | local copy | free | https://doi.org/10.7937/1FPG-VM46 |
| nnInteractive weights | promptable model, downloaded once from Hugging Face | CC BY-NC-SA 4.0 | none | nothing; download only | local | free | https://github.com/MIC-DKFZ/nnInteractive |
| GitHub | code hosting | free | none | code and docs only | - | free | https://github.com |

## Data that may leave the box

- CT volumes, masks and 3D models do not leave the machine. They are not
  committed to this repository (`.gitignore`).
- TotalSegmentator sends anonymous usage statistics unless this is turned off.
- The viewer page fetches three.js from the jsDelivr CDN. The model file is
  loaded from the local web server.
