# Reproduce the numbers

The commands start in the repository root, after the installation in the [README](../README.md). Results land in `out/`,
which is not in git. Times are for a MacBook with Apple silicon.

## All 52 patients of Adrenal-ACC-Ki67-Seg

```sh
.venv/bin/python scripts/download_adrenal_acc.py      # about 5 GB
.venv/bin/python scripts/convert_adrenal_acc.py
bash scripts/run_pipeline.sh data/adrenal_acc/nifti out/adrenal_acc     # progress in out/adrenal_acc/run.log
.venv/bin/python src/evaluation.py out/adrenal_acc
```

The conversion checks that every mask frame lies on its CT slice. `Adrenal_Ki67_Seg_014` fails this check (frames up to
5.5 mm away) and is left out, so 52 patients remain.

`run_pipeline.sh` makes the organ masks, runs the correction loop from an empty scan with a simulated doctor (first click
at the centre of the tumor, then on the largest error, accepted at Dice 0.90, at most five rounds; see
[ADR 2](adr/0002-simulated-clinician-and-model-interface.md)) and builds the 3D models. It restarts the worker every
three patients to free GPU memory and skips finished steps, so it can be stopped and started again. Each patient folder
holds `manifest.json`, `organs/`, `rounds/` and `models/`. To see the table and the 3D models:

```sh
python3 -m http.server 8000
# http://localhost:8000/viewer/cases.html?run=../out/adrenal_acc
```

## Clicks with and without the suggestion

Needs the suggestions of the finder in `out/finder_A` (from the release, or made with `src/finder.py`).

```sh
.venv/bin/python src/review_loop.py --cases out/adrenal_acc --finder out/finder_A --out out/review_loop
```

One JSON per patient: the Dice as the page opens, the wrong suggestions that are unticked, and the Dice after every click,
once from the suggestion and once from an empty scan. The whole tumor is scored; if the expert's mask has separate pieces,
only the largest one is scored. The corrected outline then becomes a 3D model, and its volume and surface are compared with the
outline. `--accept 0.9` repeats the test with the stricter limit. The older server job
(`hpc/loop_finder.py`) scored only the part of a tumor inside the searched crop; its numbers for CancerVerse are used only
for the 153 of 158 tumors that lie fully inside the crop.

## The finder on one scan

With a trained finder (next section), `MODEL` is the folder that holds `plans.json` and `fold_0/`:

```sh
MODEL=<nnUNet_results>/Dataset501_RegionFinder/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres
.venv/bin/python src/finder.py --case-dir out/adrenal_acc/<patient> --model-dir $MODEL --out out/finder_A
.venv/bin/python src/new_case.py my_scan.nii.gz --model-dir $MODEL
```

`finder.py` writes the outline (`<patient>.nii.gz`), the probability map (`<patient>_prob.nii.gz`) and the ranked
candidates (`<patient>_candidates.json`). It takes about 20 to 40 s per scan.

## Train the finder

The jobs are in [`hpc/`](../hpc/README.md), in the order they run: download, labels with the scope rule, preprocessing,
training (nnU-Net, residual encoder M, 1,000 epochs, one NVIDIA A40) and the tests. The data sets have to be downloaded
from their sources under their own terms; the CancerVerse patient split is in `hpc/splits/`.

## A session with a doctor

[CLINICIAN-SESSION.md](CLINICIAN-SESSION.md) describes it. The page then hides the expert's outline and every Dice:

```sh
scripts/review.sh --doctor --reviewer radiologist-1
.venv/bin/python src/review_summary.py out/review_doctor
```

For demonstrations, `?reference` in the address of the normal page shows the Dice against the expert's outline.

## The September prototype on KiTS23

These steps use the CT and the expert label map (1 kidney, 2 tumor, 3 cyst) of one [KiTS23](https://github.com/neheller/kits23)
case.

```sh
CT=data/case_00023/ct.nii.gz
LABELS=data/case_00023/labels.nii.gz
OUT=out/case_00023
```

1. Organ masks.

   ```sh
   .venv/bin/TotalSegmentator -i $CT -o $OUT/organs --fast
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
   TOTALSEG=.venv/bin/TotalSegmentator DEVICE=mps \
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
