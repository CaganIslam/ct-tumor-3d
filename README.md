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

Early prototype. The parts that exist run on a laptop. The central parts, the
region finder and the loop in which the clinician corrects it with a
promptable model, are designed but not built. The region finder needs a GPU
server for training.

| Part | Status |
|---|---|
| Organ segmentation | run with the TotalSegmentator command line, not wrapped yet |
| Mask to 3D model, volume kept within 0.5% on three test cases | `src/mask_to_mesh.py` |
| Fidelity check (mesh volume against mask volume) | `src/mesh_fidelity.py`, a separate script |
| Organ masks against expert masks | `src/organ_metrics.py`, kidney only |
| Viewer | `viewer/index.html` |
| Ready automatic lesion models (TotalSegmentator lesion tasks) | `scripts/run_ready_lesion_models.sh` |
| Lesion-level check of predicted regions | `src/region_metrics.py` |
| Training labels with the scope rule, nnU-Net dataset builder | `src/make_finder_labels.py`, `src/build_nnunet_dataset.py` |
| Candidate regions from a probability map; FROC metric | `src/candidates.py`, `src/froc.py` |
| Report-guided scope (lesion mentions in report text) | `src/report_flags.py` |
| Region finder (nnU-Net, one lesion class) | pipeline checked on three cases; not trained |
| Promptable models for the correction step (nnInteractive, LesionLocator, ULS+) | not implemented |
| Correction loop that stores every round | not implemented |
| Prompt tools in the interface | not implemented |

Until the loop exists, the tumor mask comes from the expert annotation of the
dataset. It stands in for the mask that a clinician would approve.

## What the prototype showed

Measured on two cases of KiTS23 (case_00023 and case_00003):

- The kidney masks of TotalSegmentator agree with the expert kidney labels
  (Dice 0.930 and 0.936).
- TotalSegmentator labels 99.1% and 93.7% of the expert tumor voxels as kidney,
  so the tumor needs its own segmentation step.
- With the current smoothing, the tumor mesh of case_00023 encloses 2.78 mL
  while its mask has 3.55 mL (-21.8%). The kidney meshes of the same case stay
  within 0.5% of their masks. The fidelity of the 3D model therefore has to be
  measured and controlled. The target is a difference of at most 5%.

Only case_00023 went through the whole chain (organ masks, 3D model, viewer).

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

## Data

This repository contains no medical images, no masks and no generated models.

The prototype used KiTS23 (kidney tumors), which is available from
https://github.com/neheller/kits23 under a CC BY-NC-SA license. Datasets and
model weights keep their own licenses, and several of them are for
non-commercial use only.

## Known gaps

- The promptable model, the correction loop and the prompt tools do not exist yet.
- Mesh coordinates are voxel indices scaled by the voxel spacing. The
  orientation stored in the image header is not applied.
- There are no automated tests yet.

## Plan

The final deliverables are due on 21 December 2026. In order:

1. Train a first region finder on public data and evaluate it on a test set in
   which every lesion is labeled.
2. Connect the finder to the correction step with a promptable model and
   simulated clinician prompts, storing every round.
3. Make the smoothing depend on the lesion size and report the fidelity with
   every exported model.
4. Run the pipeline end to end on at least 10 cases of the shared test sets.

Details are in [docs/BLUEPRINT.md](docs/BLUEPRINT.md). The survey behind the
plan is in [docs/research/](docs/research/).

## License

The code is under the MIT License, see [LICENSE](LICENSE).
