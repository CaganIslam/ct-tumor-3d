# Blueprint

> The plan and shape of the project. Keep this honest. If the plan changes, update it.

## What we're building

A system that turns a CT scan into a 3D model of an organ and its tumor with a
clinician in the loop. The clinician marks the tumor with a point, a box or a
scribble, a promptable segmentation model proposes a mask, the clinician
corrects it in rounds and approves it, and the approved mask becomes a surface
model that opens in a browser viewer.

There are two kinds of users. The clinician prepares a 3D model. The learner,
for example a student or a resident, only explores finished models. The purpose
is education and visualization. The system gives no diagnosis.

## Discovery decision (go / cautious-go / no-go)

- decision: go
- rationale: strong promptable models exist, the two models closest to this
  project report their main results with ideal prompts, and several organs with
  public radiologist tumor masks have not been tested with click prompts. A
  feasibility prototype (September 2026) showed that organ segmentation, surface
  generation and a web viewer run on a laptop.
- findings: a literature survey of 70 papers, a survey of public data and the
  midterm report of November 2026. These documents are kept outside the
  repository for now.

The formal discovery pipeline was skipped: the survey, the prototype and the
agreement on the topic with the project advisor had already answered its
questions when this repository was created.

## How it's built (schema)

```
CT volume (NIfTI)
   |
   v
organ segmentation (TotalSegmentator) --> organ masks, crop around the organ
   |
   v
promptable model behind one adapter <-- prompts (clinician or simulator)    [planned]
   |        ^
   v        | rejected: add a correction prompt
tumor mask -+   every round is stored: prompts, mask, time                  [planned]
   |
   | approved
   v
mask to mesh (resample, smooth, marching cubes) --> fidelity check          [exists]
   |
   v
viewer (three.js): organ semi-transparent, tumor solid                      [exists]
```

## Requirements

Functional. The system shall

- **FR-1** load a CT volume in NIfTI format;
- **FR-2** segment the organs automatically and show the organ of interest;
- **FR-3** propose a tumor mask automatically when an automatic model is
  available for the tumor type;
- **FR-4** accept point, box and scribble prompts on a slice and update the
  tumor mask;
- **FR-5** let the clinician accept or reject the mask and keep every round
  with its prompts, mask and time;
- **FR-6** generate a 3D surface model of organ and tumor from the approved mask;
- **FR-7** report the tumor volume and the deviation between mesh and mask;
- **FR-8** show the 3D model in an interactive viewer with rotation, zoom and a
  semi-transparent organ;
- **FR-9** export the 3D model (STL, GLB) and the mask (NIfTI);
- **FR-10** run the whole loop with simulated prompts in batch mode for
  evaluation.

Non-functional.

- **NFR-1 No diagnostic output.** The interface shows geometry and measurements
  only and carries a notice that it is not for clinical use.
- **NFR-2 Local data.** CT volumes are processed on the machine of the user or
  on the university server and are not sent to third parties.
- **NFR-3 Responsiveness.** A mask update returns within 5 seconds on the GPU
  server for a crop around the organ. This limit is a target and will be
  checked in the first runs.
- **NFR-4 Fidelity.** The volume of an exported tumor mesh differs from the
  mask volume by at most 5%.
- **NFR-5 Reproducibility.** Every reported number can be reproduced from the
  repository, and the random seeds of the simulated prompts are fixed.
- **NFR-6 Replaceable models.** Promptable models are accessed through one
  interface, so a model can be added or removed without changing the rest.

By 21 December 2026 the system is to meet FR-1, FR-2 and FR-6 to FR-10, and
FR-5 with simulated prompts. FR-3 and the interactive form of FR-4 are planned
for the follow-up course in spring 2027.

Today the prototype covers FR-2 and FR-6 for one kidney case, with the expert
mask standing in for the approved mask. The measurement behind FR-7 exists as a
separate script. The viewer of FR-8 exists, but the exported models carry no
transparency yet.

## Success criteria (21 December 2026)

- **SC-1 End-to-end pipeline.** For at least 10 CT cases of a public test set
  (not KiTS23), the system produces a tumor mask from prompts and a 3D model of
  organ and tumor that opens in the viewer.
- **SC-2 Mask quality in the pipeline.** For each of these cases the pipeline
  stores the prompts, the tumor mask that enters the 3D model and its Dice
  score against the expert mask.
- **SC-3 Fidelity.** For every exported tumor mesh, the enclosed volume differs
  from the mask volume by at most 5%, and the deviation is reported with the
  3D model.
- **SC-4 Deliverables.** This repository with installation and run
  instructions, the final report, the poster and the video.

## Out of scope

- Diagnosis and any interpretation of the lesion.
- Training a new segmentation model from scratch.
- Tracking a lesion across several scans.
- The comparison of the promptable models and the study of correction rounds.
  They belong to a separate course project (CMPE 537). Its prompt simulator and
  evaluation code will be reused here.
- More organs, a study with a clinician and the interactive user interface.
  They are planned for the follow-up course in spring 2027.

## Stack

- pipeline: Python 3.11, nibabel, NumPy, SciPy; TotalSegmentator for the organ masks
- mesh: scikit-image (marching cubes), trimesh, fast-simplification
- viewer: one static web page with three.js 0.160
- compute: a laptop for the prototype; the promptable models need a GPU server

See [STACK.md](STACK.md).

## Milestone roadmap

| Milestone | Goal | Gate / deadline |
|---|---|---|
| Milestone 1 | One promptable model runs inside the pipeline with simulated prompts, and every round is stored (FR-1, FR-5, FR-10, NFR-6) | - |
| MVP | End to end on at least 10 cases with the fidelity check (SC-1 to SC-3; FR-6 to FR-9, NFR-4) | - |
| Integration, QA & Demo | Final deliverables: installation and run instructions, final report, poster, video (SC-4) | 21 December 2026 |
| Tech Debt & Fixes | Cleanup after the gate | - |

## Open decisions

> Decisions intentionally left open. Issue-local ones live as `## Options` in their
> issue and are picked at propose time; cross-cutting ones (shared contracts,
> patterns, dependencies) are decided here or in an ADR before dependent issues start.

- first promptable model in the pipeline - options: nnInteractive (the
  reference model, needs an NVIDIA GPU) / LesionLocator (also runs on Apple
  silicon, 14 GB checkpoint) / VISTA3D - cross-cutting: follows the model
  comparison of the separate course project; if that is late, nnInteractive
- test set for the 10 cases - options: one of the public test sets shared with
  the model comparison - cross-cutting: decide here
- smoothing that depends on the lesion size - options: width scaled with the
  equivalent diameter / a small fixed width for tumors / a volume correction
  after smoothing - local: propose-time
- scene assembly for the viewer (which organs, transparency) - local: propose-time

## Open questions

- The account on the GPU server is not available yet.
- The CT volumes of the intended target organs (gallbladder, uterus, spleen,
  esophagus, bladder) require a data use agreement. Until then the public test
  sets of other tumor types are used.

## Risks

- GPU access is delayed: run LesionLocator on the laptop for the 10 cases.
- The model comparison is late: integrate nnInteractive without waiting for it.
- A model cannot be installed or run: models sit behind one adapter interface
  and are replaceable; continue with the others.
