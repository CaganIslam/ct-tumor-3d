# ct-tumor-3d

Doctor-in-the-loop 3D tumor modeling from CT.

A clinician marks a tumor on a CT scan with a click or a box. A promptable
segmentation model proposes a mask, the clinician corrects it, and the approved
mask becomes a 3D model of the organ and the tumor that can be explored in a
browser. The purpose is education and visualization. The system gives no
diagnosis.

This is my senior project (CMPE 491) at the Department of Computer Engineering,
Boğaziçi University, fall 2026.

> Research and education only. Not a medical device and not for clinical use.

## Status

Early prototype. The parts that exist run on a laptop. The central part, the
loop in which a promptable model segments the tumor from the prompts of the
clinician, is designed but not built.

| Part | Status |
|---|---|
| Organ segmentation | run with the TotalSegmentator command line, not wrapped yet |
| Mask to 3D model | `src/mask_to_mesh.py` |
| Fidelity check (mesh volume against mask volume) | `src/mesh_fidelity.py`, a separate script |
| Organ masks against expert masks | `src/organ_metrics.py`, kidney only |
| Viewer | `viewer/index.html` |
| Promptable tumor segmentation (nnInteractive, LesionLocator, VISTA3D) | not implemented |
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

5. Viewer. Serve the repository root and open the page with the model to show.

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
- `mask_to_mesh.py` writes opaque colors. The scene with one semi-transparent
  kidney and its tumor, which the viewer was built for, was assembled by hand
  in the prototype and is not reproducible from this repository yet.
- The exported meshes have inverted face winding, so `mask_to_mesh.py` prints
  negative volumes. `mesh_fidelity.py` uses the absolute value.
- Mesh coordinates are voxel indices scaled by the voxel spacing. The
  orientation stored in the image header is not applied.
- There are no automated tests yet.

## Plan

The final deliverables are due on 21 December 2026. In order:

1. Run one promptable model inside a pipeline that stores every round.
2. Make the smoothing depend on the lesion size and report the fidelity with
   every exported model.
3. Run the pipeline end to end on at least 10 cases of a public test set.

Details are in [docs/BLUEPRINT.md](docs/BLUEPRINT.md).

## License

The code is under the MIT License, see [LICENSE](LICENSE).
