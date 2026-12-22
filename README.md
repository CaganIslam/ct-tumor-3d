# ct-tumor-3d

Doctor-in-the-loop 3D tumor modeling from CT.

A region finder trained in this project marks candidate lesions in a CT scan
on its own, as one class and without naming their type. Where it is wrong or
misses a lesion, the clinician clicks on the lesion or draws a box around it,
and a promptable segmentation model segments it. The approved masks become a 3D
model of the organs and the lesions that can be explored in a browser. The
purpose is education, visualization and communication. The system gives no
diagnosis.

This is my senior project (CMPE 491) at the Department of Computer Engineering,
Boğaziçi University, fall 2026.

> Research and education only. Not a medical device and not for clinical use.

## Status

Prototype. The parts that exist run on a laptop. The correction loop runs end
to end with a simulated clinician and nnInteractive on Adrenal-ACC-Ki67-Seg:
organ context, prompts round by round, every round stored, a 3D model with its
fidelity check, and a page that lists the cases. The region finder in front of
the loop is trained on the department's GPU server (`hpc/`) and runs on the
laptop too (`src/finder.py`); its regions are round 0 of the loop. A review
page shows the finder's proposals to a clinician, takes click corrections and
builds the 3D model of the accepted lesion (`viewer/review.html`).

| Part | Status |
|---|---|
| Organ segmentation | `src/organ_context.py` (TotalSegmentator, six abdominal organs) |
| Mask to 3D model, volume kept within 0.5% on three test cases | `src/mask_to_mesh.py` |
| Fidelity check (mesh volume against mask volume) | `src/mesh_fidelity.py`, a separate script |
| Organ masks against expert masks | `src/organ_metrics.py`, kidney only |
| Viewer | `viewer/index.html` |
| Ready automatic lesion models (TotalSegmentator lesion tasks) | `scripts/run_ready_lesion_models.sh` |
| Lesion-level check of predicted regions | `src/region_metrics.py` |
| Training labels with the scope rule, nnU-Net dataset builder | `src/make_finder_labels.py`, `src/build_nnunet_dataset.py` |
| Candidate regions from a probability map; FROC metric | `src/candidates.py`, `src/froc.py` |
| Report-guided scope (lesion mentions in report text) | `src/report_flags.py` |
| Region finder (nnU-Net, one lesion class) | trained on 1,240 scans, 310 more for validation (`hpc/`); runs on one CT with `src/finder.py`; results in `docs/PROGRESS.md` |
| Promptable models for the correction step | `src/promptable.py`: nnInteractive behind one interface; LesionLocator and ULS+ planned |
| Correction loop that stores every round, with a simulated clinician | `src/session.py`, `src/prompts.py` |
| Batch run end to end, resumable | `src/run_pipeline.py`, `scripts/run_pipeline.sh` |
| Summary of a batch run | `src/evaluation.py`, `viewer/cases.html` |
| Clinician review: worklist, finder proposals, click corrections, 3D model | `src/review_server.py`, `viewer/review.html` |
| Clicks per tumor from the page's suggestions, on the whole tumor (simulated clicks) | `src/review_loop.py` |

In the batch run the expert mask of the dataset stands in for the clinician:
it decides where the simulated clinician clicks and when a mask is accepted
(Dice of at least 0.90, at most five rounds; see
[ADR 2](docs/adr/0002-simulated-clinician-and-model-interface.md)).

## What the prototype showed

The correction loop, run on 52 cases of Adrenal-ACC-Ki67-Seg with nnInteractive
and the simulated clinician (21 November 2026, laptop GPU):

- The simulated clinician accepted the mask (Dice of at least 0.90 against the
  expert mask) in 45 of 52 cases within five rounds: in 25 after the first
  click, in 12 after one correction, in 8 after two to four. In the other 7
  cases the best round is kept and marked as not accepted (Dice 0.64 to 0.89).
- Mean Dice is 0.820 after the first click and 0.910 for the kept masks.
- One round takes a median of 1.4 s (90th percentile 4.7 s); the organ masks
  take about 24 s per case.
- Every lesion mesh is within 0.51% of its mask volume (target: 5%), and all
  342 exported meshes are closed. Three adrenal gland meshes smaller than
  0.2 mL deviate by 7% to 13%.

The region finder did not take part: the loop started from the first click.
The numbers of rounds come from a simulator that sees the expert mask, so they
estimate the effort of a clinician and do not measure it.

Earlier, measured on two cases of KiTS23 (case_00023 and case_00003):

- The kidney masks of TotalSegmentator agree with the expert kidney labels
  (Dice 0.930 and 0.936).
- TotalSegmentator labels 99.1% and 93.7% of the expert tumor voxels as kidney,
  so the tumor needs its own segmentation step.
- With the first version of the smoothing, the tumor mesh of case_00023 encloses 2.78 mL
  while its mask has 3.55 mL (-21.8%). The kidney meshes of the same case stay
  within 0.5% of their masks. The fidelity of the 3D model therefore has to be
  measured and controlled. The target is a difference of at most 5%.

Of the KiTS23 cases, only case_00023 went through the whole chain (organ masks,
3D model, viewer). The mesh export has since been changed to keep the mask
volume (within 0.4% on the three KiTS23 cases checked).

## Run it

Python 3.11, tested on macOS (Apple silicon).

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The commands below use two files of one case: the CT volume and the expert
label map (1 kidney, 2 tumor, 3 cyst).

```sh
CT=data/case_00023/ct.nii.gz
LABELS=data/case_00023/labels.nii.gz
OUT=out/case_00023
```

1. Organ masks. TotalSegmentator 2.18.0 is installed in its own environment
   (`pip install TotalSegmentator`); it downloads its model weights on first use.

   ```sh
   TotalSegmentator -i $CT -o $OUT/organs --fast
   ```

2. 3D models, from the organ masks and from the expert label map.

   ```sh
   .venv/bin/python src/mask_to_mesh.py $OUT/organs $OUT/organ_models
   .venv/bin/python src/mask_to_mesh.py $LABELS $OUT/expert_models
   ```

3. Fidelity of the tumor model, and the effect of the smoothing width.

   ```sh
   .venv/bin/python src/mesh_fidelity.py check $LABELS $OUT/expert_models/tumor.stl --label 2
   .venv/bin/python src/mesh_fidelity.py sweep $LABELS --label 2
   ```

4. Organ masks against the expert labels.

   ```sh
   .venv/bin/python src/organ_metrics.py $LABELS $OUT/organs
   ```

5. Ready automatic lesion models: TotalSegmentator's liver lesion, lung nodule
   and kidney cyst tasks (their weights download on first use), then a
   lesion-by-lesion check against the expert labels. For KiTS23, the lesions
   are labels 2 and 3, and the scope (where every lesion is labeled) is
   labels 1 to 3.

   ```sh
   TOTALSEG=$(command -v TotalSegmentator) DEVICE=mps \
     sh scripts/run_ready_lesion_models.sh out/ready_models $CT
   R=out/ready_models/$(basename $CT .nii.gz)
   .venv/bin/python src/region_metrics.py --labels $LABELS \
     --lesion-labels 2 3 --scope-labels 1 2 3 \
     --pred $R/liver_lesions/liver_lesions.nii.gz $R/lung_nodules/lung_nodules.nii.gz \
       $R/kidney_cysts/kidney_cyst_left.nii.gz $R/kidney_cysts/kidney_cyst_right.nii.gz
   ```

6. Viewer. Serve the repository root and open the page with the model to show.

   ```sh
   python3 -m http.server 8000
   # http://localhost:8000/viewer/?model=../out/case_00023/expert_models/all.glb
   ```

## Run the loop on Adrenal-ACC-Ki67-Seg

Adrenal-ACC-Ki67-Seg (53 patients, contrast CT with one expert mask of the
adrenocortical carcinoma each) is public under CC BY 4.0. The first script
downloads only the segmentation series and the CT series they refer to (about
5 GB), the second converts them to NIfTI and checks that every mask frame lies
on its CT slice. One case, Adrenal_Ki67_Seg_014, fails this check (its mask
frames lie up to 5.5 mm away from the CT slices they refer to) and is left out,
so 52 cases remain.

```sh
.venv/bin/python scripts/download_adrenal_acc.py --out data/adrenal_acc/dicom
.venv/bin/python scripts/convert_adrenal_acc.py --dicom data/adrenal_acc/dicom --out data/adrenal_acc/nifti
```

Then run every case: organ masks, the correction loop with the simulated
clinician (nnInteractive; its weights download on first use), the relation of
the region to the organs, and the 3D models. The shell loop restarts the worker
every three cases to free GPU memory, and finished steps are skipped, so the
run can be stopped and resumed.

```sh
TOTALSEG=$(command -v TotalSegmentator) sh scripts/run_pipeline.sh data/adrenal_acc/nifti out/adrenal_acc
.venv/bin/python src/evaluation.py out/adrenal_acc
python3 -m http.server 8000
# http://localhost:8000/viewer/cases.html?run=../out/adrenal_acc
```

Each case folder holds `manifest.json` (prompts, Dice and time per round,
organ relations, model statistics), `organs/`, `rounds/round_<k>.nii.gz` and
`models/` (STL per structure and `all.glb`). Tests: `.venv/bin/python -m pytest tests`.

## Data

This repository contains no medical images, no masks and no generated models.

The prototype used KiTS23 (kidney tumors), which is available from
https://github.com/neheller/kits23 under a CC BY-NC-SA license. The batch run
uses Adrenal-ACC-Ki67-Seg from The Cancer Imaging Archive under CC BY 4.0
(Ahmed, A. et al., https://doi.org/10.7937/1FPG-VM46). Datasets and model
weights keep their own licenses, and several of them are for non-commercial use
only: the nnInteractive weights are CC BY-NC-SA 4.0.

## Review a case

The finder's output for a case (`<case>.nii.gz` mask, `<case>_prob.nii.gz`,
`<case>_candidates.json`) comes from `src/finder.py`, either by running the
model on the laptop or from a probability map computed on the GPU server
(`hpc/test_finder.py --save-prob`):

```sh
MODEL=<nnUNet_results>/Dataset501_RegionFinder/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres
.venv/bin/python src/finder.py --case-dir out/adrenal_acc/<case> --model-dir $MODEL --out out/finder_A
.venv/bin/python src/finder.py --case-dir out/adrenal_acc/<case> --from-prob <case>_prob.nii.gz --out out/finder_A
.venv/bin/python src/review_server.py --cases out/adrenal_acc --finder out/finder_A --review out/review
# http://127.0.0.1:8732
```

A scan nobody has labeled goes the whole way with one command: organ masks
(TotalSegmentator), organ meshes and the finder; it then appears in the
worklist (about 35 s for the organs and 35 s for the finder on the laptop):

```sh
.venv/bin/python src/new_case.py <ct.nii.gz> --model-dir $MODEL --totalseg $(command -v TotalSegmentator) --cases out/new
.venv/bin/python src/review_server.py --cases out/adrenal_acc out/new
```

The page opens on the axial slice that holds the tumor's longest diameter, seen
as in a radiology viewer (the patient's right on the left). The finder's
suggestion is outlined and measured there; the panel on the right shows the 3D
model, the longest axial diameter (RECIST long axis) and the volume. The doctor
unticks what is not tumor, corrects the outline with `Add` or `Remove` and a
click (keys `A`, `R`, `Esc`, undo with `Ctrl Z`) and presses `Confirm`. Scrolling
or the arrow keys change the slice, pinching zooms, dragging with the right
button changes the contrast, and `Show 3 planes` adds the coronal and sagittal
slices. Confirming builds the tumor mesh in scanner coordinates and checks its
volume against the mask; a confirmed case can be edited again from where it was
left. Every action is logged with its time in `out/review/<case>/log.json`. With
`?reference` in the address the page also shows the Dice against the expert mask,
for demonstrations only. NiiVue is served from `viewer/vendor/`, so the page works
without internet. The trained finder is not published (its training data are
licensed for non-commercial use without redistribution).

`scripts/review.sh` starts the server and opens the page. With `--doctor` it
runs a clinician session (`docs/CLINICIAN-SESSION.md`): five chosen cases in a
fixed order, no reference mask or Dice on the page, logs and a feedback form in
`out/review_doctor`, summarised by `src/review_summary.py`:

```sh
scripts/review.sh --doctor --reviewer radiologist-1
.venv/bin/python src/review_summary.py out/review_doctor
```

## Known gaps

- In the batch run the prompts come from a simulator; the review page takes
  real clicks. A first try with an intern doctor (21 December 2026, five cases, no
  corrections made) is not counted as a result; a study with doctors is still open.
- The finder is weak on lesions below 5 mL.
- The batch run writes its meshes in scanner coordinates (RAS, mm) and the
  viewer shows them from the front (`frame=ras`). `src/mask_to_mesh.py` on its
  own still writes voxel indices scaled by the voxel spacing.
- The tests cover the prompt simulator, the loop with a toy model and the mesh
  volume; there is no test of a real model adapter yet.

## Plan

The final deliverables are due on 21 December 2026. In order:

1. Train a first region finder on public data and evaluate it on a test set in
   which every lesion is labeled (done: models A, B and C, three test sets).
2. Connect the finder to the correction step (done: round 0 of the loop and
   the review page).
3. Make the smoothing depend on the lesion size and report the fidelity with
   every exported model.
4. Run the pipeline end to end on at least 10 cases of the shared test sets
   (done for the loop on Adrenal-ACC-Ki67-Seg; the finder is still missing).

Details are in [docs/BLUEPRINT.md](docs/BLUEPRINT.md). The survey behind the
plan is in [docs/research/](docs/research/).

## License

The code is under the MIT License, see [LICENSE](LICENSE).
