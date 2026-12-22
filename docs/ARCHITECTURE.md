# Architecture & conventions

> Constraints, structure, and the patterns/methods this project uses.
> **Read before writing code** and follow what's here instead of inventing new ways.
> When a structural decision changes, record an ADR in `docs/adr/` and update this file.

## Folder structure

```
src/
  run_pipeline.py     batch run of a dataset, step by step, resumable (FR-10)
  organ_context.py    TotalSegmentator organ masks; overlap and distance of the region to each organ
  session.py          the correction loop of one case; stores every round
  prompts.py          prompt record and the simulated clinician
  promptable.py       promptable models behind one interface (nnInteractive)
  evaluation.py       summary of a batch run (CSV, JSON for the viewer, Markdown)
  mask_to_mesh.py     masks to one STL per structure and all.glb
  mesh_fidelity.py    mesh volume against mask volume (check, sweep)
  organ_metrics.py    TotalSegmentator kidney masks against expert labels
  region_metrics.py   predicted regions against expert lesions, lesion by lesion
  make_finder_labels.py   training label map with the scope rule (0, 1, ignore)
  build_nnunet_dataset.py nnU-Net v2 raw dataset from a list of cases
  candidates.py       candidate regions from a probability map, ranked
  froc.py             lesion-level FROC (self-test included)
  report_flags.py     lesion mentions of the target organs in report text (self-test included)
  select_merlin_cases.py  choice of Merlin Plus cases
  finder.py           the trained finder on one CT, or from a probability map of the server
  new_case.py         a scan without labels: organ masks, organ meshes and, with a trained finder, suggestions
  review_server.py    the review page's server: suggestions, clicks, 3D preview, confirm, log
  measure.py          longest axial diameter of a mask
  review_loop.py      clicks per tumor from the page's suggestions, with a simulated doctor
  review_summary.py   summary of a session with a doctor
scripts/
  review.sh           starts the review page
  run_pipeline.sh     restarts run_pipeline.py every three cases (frees GPU memory)
  download_adrenal_acc.py, convert_adrenal_acc.py   Adrenal-ACC-Ki67-Seg from TCIA to NIfTI
  run_ready_lesion_models.sh   TotalSegmentator lesion tasks (ready-model baseline)
  check_finder_slot.py   checks round 0 of the loop with made-up candidates
viewer/
  review.html         the review page (NiiVue, served from vendor/)
  index.html          static three.js page that loads a GLB file
  cases.html          table of a batch run with a link to each 3D model
hpc/                  Slurm jobs that build, train and test the finder on the GPU server
tests/                pytest: click simulator, loop with a toy model, review server, mesh volume
docs/                 living docs and decision records; REPRODUCE.md has the commands behind the numbers
```

The scripts are flat; there is no package to install.

## Patterns & methods we use

- **Data layout:** no database. Each case is a folder with a JSON manifest that
  links its parts.

  | Object | Format | Content |
  |---|---|---|
  | Case manifest | JSON | dataset and case identifier, license, list of rounds, approved mask, exported models |
  | CT volume | NIfTI | intensities in Hounsfield units with the voxel spacing |
  | Organ masks | NIfTI | one mask per structure from the organ segmentation |
  | Prompt | JSON record | type (point, box, scribble), coordinates, positive or negative, round number, source (clinician or simulator) |
  | Tumor mask | NIfTI | mask after each round; the approved one is marked |
  | Surface model | STL, GLB | mesh of organ and tumor with its statistics (triangles, volume, deviation from the mask) |
  | Evaluation record | JSON, CSV | Dice, number of prompts and time for every round |

- **Model access:** an adapter has `set_volume(volume)`, `set_initial_mask(mask)`
  and `segment(prompts)`, where `prompts` is the full list of the case so far;
  it returns the mask after the last prompt. An adapter may keep state between calls, but must start over
  when the list is not a continuation. Arrays are in the voxel order of the NIfTI
  file. Nothing else in the system knows which model runs (ADR 2).
- **Simulated clinician:** first click at the centre of the largest lesion, then
  a click at the most interior point of the largest error region; accepts at
  Dice 0.90, at most five rounds; keeps the best round when none is accepted
  (ADR 2). The click test of the review page (`review_loop.py`) accepts at 0.85.
- **Region finder in the loop:** `run_pipeline.py --finder-dir` takes one binary
  candidate mask per case on the CT grid. The candidates are round 0: kept when
  they hit an expert lesion (IoU of at least 0.1), rejected otherwise; the kept
  regions are the starting mask of the promptable model.
- **Case folder:** `manifest.json`, `organs/`, `rounds/round_<k>.nii.gz`,
  `models/`; the manifest lists the finished steps, and the batch runner skips
  them.
- **Scope rule for training labels:** every training case of the region finder
  has the values 0 (background inside the scope), 1 (lesion) and the ignore
  label (everything outside the scope). The scope is the union of the
  TotalSegmentator masks of the organs in which the dataset labels every
  lesion, dilated by a margin; lesion voxels are always 1. The ignore label
  must be the highest label value and be named `ignore` in `dataset.json`.
- **Detection metrics:** false positives are counted only inside a scope where
  every lesion is labeled; outside it they cannot be judged.
- **Mesh export:** the marching-cubes iso-level is chosen so that the surface
  encloses the mask volume; Taubin smoothing uses nu > lambda; organs are
  exported semi-transparent, lesions opaque. The batch run moves every mesh to scanner
  coordinates (RAS, mm) with the affine of the image, and the viewer turns RAS
  models to a front view.
- **Report-guided scope:** for datasets that leave some lesions unannotated
  (Merlin Plus), an organ whose report mentions a lesion without a mask is
  ignored.
- **Merlin data:** images, masks and models trained on them never enter this
  repository or public figures (license).
- **Units:** millimeters for coordinates, milliliters for volumes.
- **Script output:** measurements are printed as one JSON object per line.
- **Naming:** `snake_case` for Python files; branches are
  `<type>/<area>/<slug>-<issue>`.
- **Tests:** `pytest tests` covers the prompt simulator, the loop with a toy
  model, the review server and the mesh volume of a small sphere. A change to the meshing code is
  also verified by running it on a reference case and comparing the STL files
  and the fidelity numbers with the previous output. Planned: one test per model
  adapter, a regression test on two reference cases, and a check of the
  selected test cases against the training lists of the models.

## Training the finder: what to get right

The network is nnU-Net's residual encoder (preset M), unchanged. Large benchmarks find that well-configured CNN U-Nets
match or beat transformer and Mamba networks (nnU-Net Revisited, MICCAI 2024), and nnInteractive builds on the same
family. The work was in the data, and three things decide whether a run can be repeated:

- **Orientation.** The data sets store their files in different orientations, and a mask file does not always use the
  orientation of its scan. Scan and mask are both turned to RAS before anything else, and the mask is matched to the
  scan through the affines (`mask_like` in `hpc/prep_finder_data.py`, `tests/test_prep_orientation.py`). A run whose
  labels are flipped trains without an error message; look at a few cases and at the validation Dice of every source
  data set, not only at the mean.
- **Crop to the scope.** Each scan is cropped to the organs its data set really labels, plus a margin; the rest gets the
  ignore label. This keeps unlabeled lesions out of the background and makes the data small enough for the server.
- **Disk quota.** The server gives 80 GB. Scans are downloaded one at a time, prepared, and deleted, so only the crops
  stay. The job order is in `hpc/README.md`.

## Constraints (the "always / never" list)

- Always: report the deviation between mesh volume and mask volume with every
  exported tumor model (target: at most 5%).
- Always: keep CT data on the local machine or the university server.
- Always: fix the random seeds of simulated prompts.
- Always: write code, comments and docs in English.
- Never: commit scans, masks, trained weights or generated models. The one exception is the screenshot in the README
  (Adrenal-ACC-Ki67-Seg, CC BY 4.0, with its source).
- Never: output a diagnosis or an interpretation of the lesion.

## Tooling

- commit/PR grammar: `<type>(<area>): subject` (see `commitlint.config.js`)
- areas: `pipeline, mesh, viewer, eval, docs, repo`
  - `pipeline` - organ context, model adapters, session loop, prompts
  - `mesh` - mask to mesh, scene assembly, fidelity check
  - `viewer` - the web viewer
  - `eval` - metrics and evaluation scripts
  - `docs` - README, living docs, decision records
  - `repo` - labels, milestones, CI and repository configuration
- CI: the pull request title is linted. There is no test workflow yet.
- `main` is protected: changes arrive through pull requests.

## Decisions

See `docs/adr/` for the rationale behind structural choices.
