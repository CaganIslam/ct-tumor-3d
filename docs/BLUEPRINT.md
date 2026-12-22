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
region finder (nnU-Net, one class) --> candidate regions                   [exists]
   |
   v
clinician review <-- click or box --> promptable model updates a mask      [exists]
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
[ARCHITECTURE.md](ARCHITECTURE.md) and
[research/01-methods-and-models.md](research/01-methods-and-models.md).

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
  server for a crop around the organ. It was measured on the laptop instead,
  see the status below.
- **NFR-4 Fidelity.** The volume of an exported tumor mesh differs from the
  mask volume by at most 5%.
- **NFR-5 Reproducibility.** Every reported number can be reproduced from the
  repository, the random seeds of the simulated prompts are fixed, and the
  split between training and test data is stored with the code.
- **NFR-6 Replaceable models.** Promptable models are accessed through one
  interface, so a model can be added or removed without changing the rest.

Status at the end of CMPE 491 (22 December 2026): FR-1 to FR-10 are built, except the box of FR-4: the system takes clicks only.
FR-4 and FR-5 work in batch mode with simulated clicks and on the review page with a doctor's clicks. The page exports STL
and NIfTI, the batch run also GLB (FR-9). The page
hides the score and orders the suggestions by it (FR-3). NFR-4 holds for every lesion mesh, and NFR-3 for the median
click on the laptop (1.4 s; 90th percentile 4.7 s). FR-11 and FR-12 are planned for the follow-up course in spring 2027.

## Success criteria (21 December 2026)

- **SC-1 Region finder.** Trained on public data and tested organ by organ on held-out CancerVerse patients, on
  Adrenal-ACC-Ki67-Seg and on Merlin Plus. *Met.* Merlin Plus became an external test; the variant trained with some of its
  scans (model C) does not count, see [PROGRESS.md](PROGRESS.md). The comparison with the nnU-Net released with Merlin Plus was not done.
- **SC-2 End-to-end pipeline.** Finder, simulated corrections, stored results and a 3D model for at least 10 cases. *Met*
  on 52 Adrenal-ACC-Ki67-Seg cases.
- **SC-3 Fidelity.** Every exported lesion mesh within 5% of its mask volume, reported with the model. *Met:* at most
  0.51% on 52 lesions.
- **SC-4 Deliverables.** This repository with instructions, the final report, the poster and the [video](https://youtu.be/6cxx_wi7lcg). *Met.*

## Out of scope

- Diagnosis and any interpretation of a lesion, including naming its type.
- Tracking a lesion across several scans.
- The comparison of the promptable models and the study of correction rounds.
  They belong to a separate course project (CMPE 537). Its prompt simulator and
  evaluation code are reused here.
- In the follow-up course (spring 2027), not before: a study with doctors, the
  "no region" decision, the patient sharing page and more organs.

## Stack

- pipeline: Python 3.11, nibabel, NumPy, SciPy; TotalSegmentator for the organ masks
- region finder: nnU-Net v2 (residual encoder presets), trained on a GPU server
- mesh: scikit-image (marching cubes), trimesh, fast-simplification
- viewer: one static web page with three.js 0.160
- compute: a laptop for the whole system; a GPU server for training the finder and for the large tests

See [STACK.md](STACK.md).

## Milestone roadmap

| Milestone | Goal | State |
|---|---|---|
| Milestone 1 | First region finder trained (scope rule, ResEnc M, one fold) and evaluated (SC-1; FR-3) | done; the comparison with the ready models was left out |
| MVP | Finder, correction step with simulated prompts, 3D model with fidelity check, end to end on at least 10 cases (SC-2, SC-3; FR-1, FR-4 to FR-10, NFR-4, NFR-6) | done, 52 cases |
| Integration, QA & Demo | Final deliverables: installation and run instructions, final report, poster, video (SC-4) | done, 22 December 2026 |
| Tech Debt & Fixes | Cleanup | open |

## Decisions that were open at the start

- Promptable model for the correction step: nnInteractive. It also runs on Apple silicon, and it sits behind the interface
  of [ADR 2](adr/0002-simulated-clinician-and-model-interface.md), so it can be replaced.
- Scope margin around the organ masks: fixed, 10 mm.
- Hit rule for detection: 3D IoU of at least 0.1.
- Smoothing: the width is a tenth of the equivalent diameter of the lesion (0.5 to 2.5 mm), and the level of the surface is
  chosen so that the mesh keeps the volume of the mask.
- 3D scene: organs semi-transparent, lesions solid.

## Open questions for the follow-up course

- How many clicks and how much time do real doctors need? All clicks so far are simulated.
- Which score threshold says "no region" safely? It has to be chosen on scans without lesions.
- Were the Merlin Plus training labels of model C flipped? The orientation of the files still has to be checked, see
  [PROGRESS.md](PROGRESS.md), 2026-12-22, "Model C does not count".

## Risks and what happened

- GPU access: the department's GPU server was available from the end of November; one training took 20 hours.
- Lesion types left unlabeled inside a dataset's own scope still count as background. This is not solved.
- Large data: scans were downloaded one at a time, cropped and deleted, so the 80 GB quota was enough.
- Small lesions: under 5 mL the finder misses more than half. This is the main weakness.
