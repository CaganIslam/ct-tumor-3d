# Blueprint

> The plan and shape of the project. Keep this honest. If the plan changes, update it.

## What we're building

A system that turns a CT scan into a 3D model of organs and focal lesions with
a clinician in the loop. It works in four stages, from the easiest to the
hardest:

1. A region finder trained in this project marks candidate regions on its own:
   any focal lesion (tumor, cyst, nodule, metastasis, stone, enlarged lymph
   node) as one class, without naming its type.
2. Where the finder is wrong or has missed a lesion, the clinician clicks on the
   lesion or draws a box around it, and a promptable model segments it.
3. The two form one review loop: the finder proposes, the clinician approves or
   corrects.
4. Last, the finder reports that no candidate region exceeds its threshold.

In the first semester the finder is evaluated on two target organs with
public radiologist masks but few published results: the adrenal glands and
the spleen (see [research/03-target-organs.md](research/03-target-organs.md)).

The approved masks become a surface model that opens in a browser viewer. In
the second semester the clinician can share the model with the patient through
a sharing page. There are three kinds of users: the clinician prepares a 3D
model, the learner (a student or a resident) explores finished models, and the
patient receives a model the clinician shares. The purpose is education,
visualization and communication. The system gives no diagnosis.

## Discovery decision (go / cautious-go / no-go)

- decision: go
- rationale: strong promptable models exist, the two models closest to this
  project report their main results with ideal prompts, and several organs with
  public radiologist tumor masks have not been tested with click prompts. A
  feasibility prototype (September 2026) showed that organ segmentation, surface
  generation and a web viewer run on a laptop.
- findings: a literature survey of 70 papers (September 2026), and the survey
  of 15 November 2026 on finding lesions of any type and on public data:
  [research/01-methods-and-models.md](research/01-methods-and-models.md) and
  [research/02-data-inventory.md](research/02-data-inventory.md).

The formal discovery pipeline was skipped: the survey, the prototype and the
agreement on the topic with the project advisor had already answered its
questions when this repository was created.

## How it's built (schema)

```
CT volume (NIfTI)
   |
   v
organ segmentation (TotalSegmentator) --> organ masks                       [exists]
   |
   v
region finder (nnU-Net, one class) --> candidate regions                   [planned]
   |
   v
clinician review <-- click or box --> promptable model updates a mask      [planned]
   |                  every round is stored: prompts, masks, time
   | approved
   v
mask to mesh (resample, smooth, marching cubes) --> fidelity check          [exists]
   |
   v
viewer (three.js): organ semi-transparent, lesions solid                    [exists]
```

Training the region finder: public datasets are merged into one lesion class.
Each dataset labels every lesion only in some organs (its scope), so voxels
outside the scope get nnU-Net's ignore label and do not enter the loss. The
scope comes from TotalSegmentator organ masks, dilated by a margin. See
[ARCHITECTURE.md](ARCHITECTURE.md) and research 1.

## Requirements

Functional. The system shall

- **FR-1** load a CT volume in NIfTI format;
- **FR-2** segment the organs automatically and show the organ of interest;
- **FR-3** mark candidate regions automatically, as one class without a lesion
  type, ranked by confidence;
- **FR-4** accept a click or a box on a slice and segment the lesion it points
  to with a promptable model;
- **FR-5** let the clinician accept or reject each region and keep every round
  with its prompts, masks and time;
- **FR-6** generate a 3D surface model of the organs and the approved regions;
- **FR-7** report the volume of each region and the deviation between mesh and
  mask;
- **FR-8** show the 3D model in an interactive viewer with rotation, zoom and a
  semi-transparent organ;
- **FR-9** export the 3D model (STL, GLB) and the mask (NIfTI);
- **FR-10** run the whole loop with simulated prompts in batch mode for
  evaluation;
- **FR-11** report that no candidate region exceeds the threshold when the
  scan-level score is below it;
- **FR-12** let the clinician share a 3D model with a patient through a
  sharing page.

Non-functional.

- **NFR-1 No diagnostic output.** The interface shows regions, geometry and
  measurements only, never a lesion type, and carries a notice that it is not
  for clinical use. A missing candidate is reported as "no region exceeded the
  threshold", not as a normal scan.
- **NFR-2 Local data.** CT volumes are processed on the machine of the user or
  on the university server and are not sent to third parties.
- **NFR-3 Responsiveness.** A mask update returns within 5 seconds on the GPU
  server for a crop around the organ. This limit is a target and will be
  checked in the first runs.
- **NFR-4 Fidelity.** The volume of an exported tumor mesh differs from the
  mask volume by at most 5%.
- **NFR-5 Reproducibility.** Every reported number can be reproduced from the
  repository, the random seeds of the simulated prompts are fixed, and the
  split between training and test data is stored with the code.
- **NFR-6 Replaceable models.** Promptable models are accessed through one
  interface, so a model can be added or removed without changing the rest.

By 21 December 2026 the system is to meet FR-1 to FR-3 and FR-6 to FR-10, and
FR-4 and FR-5 with simulated prompts. The interactive form of FR-4, FR-11 and
FR-12 are planned for the follow-up course in spring 2027.

Today the prototype covers FR-2, FR-4 and FR-5 with simulated prompts, FR-6
to FR-10 and NFR-4 to NFR-6 on Adrenal-ACC-Ki67-Seg: organ masks, the
correction loop with nnInteractive and the simulated clinician of ADR 2 (every
round stored), 3D models with their fidelity, a batch mode and a page that
lists the cases. The region finder (FR-1, FR-3) is not trained, so the loop
starts from the clinician's first click. The ready automatic lesion models
(TotalSegmentator's lesion tasks) can be run and checked lesion by lesion.

## Success criteria (21 December 2026)

- **SC-1 Region finder.** A first version is trained in this project on public
  data and on the training part of Merlin Plus, and evaluated organ by organ:
  held-out Merlin Plus scans of the adrenal glands and the spleen (false
  positives counted inside the organ) and Adrenal-ACC-Ki67-Seg as an external
  adrenal test. Lesion-level sensitivity is reported at fixed numbers of false
  positives per scan, next to the Merlin Plus nnU-Net where a fair comparison
  is possible.
- **SC-2 End-to-end pipeline.** For at least 10 CT cases of the adrenal glands
  and the spleen (held-out Merlin Plus scans and Adrenal-ACC-Ki67-Seg), the system runs the finder, adds simulated clinician
  prompts for missed or wrong lesions, runs a promptable model, stores every
  round and produces a 3D model that opens in the viewer.
- **SC-3 Fidelity.** For every exported lesion mesh, the enclosed volume
  differs from the mask volume by at most 5%, and the deviation is reported
  with the 3D model.
- **SC-4 Deliverables.** This repository with installation and run
  instructions, the final report, the poster and the video.

## Out of scope

- Diagnosis and any interpretation of a lesion, including naming its type.
- Tracking a lesion across several scans.
- The comparison of the promptable models and the study of correction rounds.
  They belong to a separate course project (CMPE 537). Its prompt simulator and
  evaluation code will be reused here.
- In the follow-up course (spring 2027), not before: the "no region" decision,
  the patient sharing page, the target organs (gallbladder, uterus, spleen,
  esophagus, bladder), a study with a clinician and the interactive interface.

## Stack

- pipeline: Python 3.11, nibabel, NumPy, SciPy; TotalSegmentator for the organ masks
- region finder: nnU-Net v2 (residual encoder presets), trained on a GPU server
- mesh: scikit-image (marching cubes), trimesh, fast-simplification
- viewer: one static web page with three.js 0.160
- compute: a laptop for the prototype; the promptable models need a GPU server

See [STACK.md](STACK.md).

## Milestone roadmap

| Milestone | Goal | Gate / deadline |
|---|---|---|
| Milestone 1 | First region finder trained (scope rule, ResEnc M, one fold) and evaluated next to the ready models (SC-1; FR-3) | - |
| MVP | Finder, correction step with simulated prompts, 3D model with fidelity check, end to end on at least 10 cases (SC-2, SC-3; FR-1, FR-4 to FR-10, NFR-4, NFR-6) | - |
| Integration, QA & Demo | Final deliverables: installation and run instructions, final report, poster, video (SC-4) | 21 December 2026 |
| Tech Debt & Fixes | Cleanup after the gate | - |

## Open decisions

> Decisions intentionally left open. Issue-local ones live as `## Options` in their
> issue and are picked at propose time; cross-cutting ones (shared contracts,
> patterns, dependencies) are decided here or in an ADR before dependent issues start.

- first promptable model for the correction step - options: nnInteractive (the
  reference model, needs an NVIDIA GPU) / LesionLocator (runs on Apple silicon,
  14 GB checkpoint) / ULS+ (one click) - cross-cutting: follows the model
  comparison of the separate course project; if that is late, nnInteractive
- scope margin around the organ masks - options: fixed margin in mm / margin
  scaled with the organ size - cross-cutting: decide before the first training
- hit rule for detection - options: any overlap / 3D IoU of at least 0.1 /
  center inside the lesion - cross-cutting: decide before the first evaluation
- smoothing that depends on the lesion size - options: width scaled with the
  equivalent diameter / a small fixed width for lesions / a volume correction
  after smoothing - local: propose-time
- scene assembly for the viewer (which organs, transparency) - local: propose-time

## Open questions

- The account on the GPU server is not available yet.
- The DeepLesion test needs the DeepLesion images from the NIH; their size has
  not been checked.
- The CT volumes of the target organs require a data use agreement.

## Risks

- GPU access is delayed: train the default nnU-Net configuration with fewer
  epochs on Google Colab, or report the ready models only and move the training
  to the start of the follow-up course.
- Lesion types left unlabeled inside a dataset's own scope stay as wrong
  negatives: add pseudo-labels from ready models in a second round.
- The data are large: start with about 100 GB plus KiTS23, downloaded directly
  to the server.
- A promptable model cannot be installed or run: models sit behind one adapter
  interface and are replaceable.
