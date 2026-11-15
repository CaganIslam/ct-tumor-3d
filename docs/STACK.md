# Stack & providers

> The internal stack plus every external provider/dependency: role, tier, env var(s),
> data sent, data residency, cost, and link.
> Doubles as the privacy / data-flow map: **check this before sending confidential data
> to any provider.**

## Stack

- language / runtime: Python 3.11
- libraries: nibabel, NumPy, SciPy, scikit-image, trimesh, fast-simplification
  (versions in `requirements.txt`)
- organ segmentation: TotalSegmentator 2.18.0 (nnU-Net, PyTorch), installed in
  its own environment and called from the command line
- viewer: one static HTML page with three.js 0.160
- datastore: none; files in a folder per case
- hosting: none; everything runs locally

Planned: nnInteractive, LesionLocator and VISTA3D as promptable models, on a
GPU server. The checkpoints of nnInteractive and LesionLocator are released for
non-commercial use.

## External providers

No provider needs an account or a key.

| Provider | Role | Tier/plan | Env var(s) | Data sent | Residency | Cost | Link |
|---|---|---|---|---|---|---|---|
| TotalSegmentator | organ masks; runs locally, downloads its model weights on first use | open source (Apache 2.0) | none | anonymous usage statistics by default (see its documentation to turn them off); no image data | local | free | https://github.com/wasserth/TotalSegmentator |
| jsDelivr | serves three.js to the viewer page | public CDN | none | the request of the browser for the library; no model data | - | free | https://www.jsdelivr.com |
| KiTS23 | CT volumes and expert masks of the prototype | CC BY-NC-SA | none | nothing; download only | local copy | free | https://github.com/neheller/kits23 |
| GitHub | code hosting | free | none | code and docs only | - | free | https://github.com |

## Data that may leave the box

- CT volumes, masks and 3D models do not leave the machine. They are not
  committed to this repository (`.gitignore`).
- TotalSegmentator sends anonymous usage statistics unless this is turned off.
- The viewer page fetches three.js from the jsDelivr CDN. The model file is
  loaded from the local web server.
