# Architecture & conventions

> Constraints, structure, and the patterns/methods this project uses.
> **Read before writing code** and follow what's here instead of inventing new ways.
> When a structural decision changes, record an ADR in `docs/adr/` and update this file.

## Folder structure

```
src/
  mask_to_mesh.py     masks to one STL per structure and all.glb
  mesh_fidelity.py    mesh volume against mask volume (check, sweep)
  organ_metrics.py    TotalSegmentator kidney masks against expert labels
  region_metrics.py   predicted regions against expert lesions, lesion by lesion
  make_finder_labels.py   training label map with the scope rule (0, 1, ignore)
  build_nnunet_dataset.py nnU-Net v2 raw dataset from a list of cases
  candidates.py       candidate regions from a probability map, ranked
  froc.py             lesion-level FROC (self-test included)
  report_flags.py     lesion mentions of the target organs in report text (self-test included)
scripts/
  run_ready_lesion_models.sh   TotalSegmentator lesion tasks (ready-model baseline)
viewer/
  index.html          static three.js page that loads a GLB file
docs/                 living docs and decision records
```

The scripts are flat for now. They move into the modules below as those are built.

| Module (planned) | Role |
|---|---|
| `finder` | trains the region finder (nnU-Net, one lesion class) and applies it; builds the label maps of the scope rule |
| `session` | owns the state of a case and drives the loop |
| model adapters | one adapter per promptable model (nnInteractive, LesionLocator, VISTA3D) behind one interface |
| `prompts` | prompt types and the clinician simulator (reused from the CMPE 537 project) |
| meshing | mask to mesh, scene assembly for the viewer, fidelity check |
| `evaluation` | reads the stored rounds and the exported meshes and computes the metrics; the two analysis scripts are its starting point |

## Patterns & methods we use

- **Data layout:** no database. Each case is a folder with a JSON manifest that
  links its parts.

  | Object | Format | Content |
  |---|---|---|
  | Case manifest | JSON | dataset and case identifier, license, list of rounds, approved mask, exported models |
  | CT volume | NIfTI | intensities in Hounsfield units with the voxel spacing |
  | Organ masks | NIfTI | one mask per structure from the organ segmentation |
  | Prompt | JSON record | type (point, box, scribble), coordinates, positive or negative, round number, source (clinician or simulator) |
  | Tumor mask | NIfTI | mask after each round; the last one is marked as approved |
  | Surface model | STL, GLB | mesh of organ and tumor with its statistics (triangles, volume, deviation from the mask) |
  | Evaluation record | JSON, CSV | Dice, number of prompts and time for every round |

- **Model access:** an adapter takes the cropped volume, the list of prompts and
  the previous mask, and returns a new mask. Nothing else in the system knows
  which model runs.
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
  exported semi-transparent, lesions opaque.
- **Report-guided scope:** for datasets that leave some lesions unannotated
  (Merlin Plus), an organ whose report mentions a lesion without a mask is
  ignored.
- **Merlin data:** images, masks and models trained on them never enter this
  repository or public figures (license).
- **Units:** millimeters for coordinates, milliliters for volumes.
- **Script output:** measurements are printed as one JSON object per line.
- **Naming:** `snake_case` for Python files; branches are
  `<type>/<area>/<slug>-<issue>`.
- **Tests:** there is no test suite yet. Until one exists, a change to the
  meshing code is verified by running it on a reference case and comparing the
  STL files and the fidelity numbers with the previous output. Planned: unit
  tests for the prompt simulator, one test per model adapter, a regression test
  on two reference cases, and a check of the selected test cases against the
  training lists of the models.

## Constraints (the "always / never" list)

- Always: report the deviation between mesh volume and mask volume with every
  exported tumor model (target: at most 5%).
- Always: keep CT data on the local machine or the university server.
- Always: fix the random seeds of simulated prompts.
- Always: write code, comments and docs in English.
- Never: commit medical images, masks or generated models.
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
