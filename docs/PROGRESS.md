# Progress log

> The project's memory: what has been done. Newest first.
> **Append an entry after every issue / PR / milestone.** One short bullet block each.

<!-- Template for an entry:

## YYYY-MM-DD - <short title>
- Issue: #N  ·  PR: #M  ·  Milestone: <name>
- What changed: <one or two plain lines>
- Notes for next time: <anything that will save future-you time>
-->

## 2026-11-16 - Target organs, volume-keeping meshes, training pipeline checked

- What changed:
  - target organs for the first semester: adrenal glands and spleen
    (`docs/research/03-target-organs.md`; Merlin Plus 262 and 186 tumor
    masks, Adrenal-ACC-Ki67-Seg as external adrenal test);
  - `mask_to_mesh.py`: iso-level chosen so that the surface encloses the mask
    volume, Taubin with nu > lambda, Gaussian width a tenth of the equivalent
    diameter (0.5 to 2.5 mm), outward normals, organs semi-transparent;
  - viewer: each mesh gets its own material (meshes without a glTF material
    shared one default material, so the last mesh decided the transparency);
  - new: `make_finder_labels.py`, `build_nnunet_dataset.py`, `candidates.py`,
    `froc.py`, `report_flags.py`, `select_merlin_cases.py`.
- Verification:
  - expert masks of KiTS23 case_00023, 00003, 00000: mesh volume within 0.4%
    of the mask for the three tumors and the three kidneys, checked with
    `mesh_fidelity.py check`; the fixed level 0.5 gives -27.6% for the
    3.55 mL tumor;
  - the viewer shows the tumor through the semi-transparent kidney (headless
    Chrome screenshot);
  - `froc.py --selftest` and `report_flags.py --selftest` (11 sentences) pass;
    the scope rule passes a synthetic case;
  - dry run on the three KiTS23 cases (laptop, mps): nnU-Net
    `--verify_dataset_integrity` accepts the ignore label; preprocessing 69 s,
    one epoch 1,612 s, prediction of one case 464 s; maximum probability after
    one epoch 0.06, FROC sensitivity 0 (no usable model, pipeline check only).
- Notes for next time:
  - FROC hits need an IoU of at least 0.1 by default: with "any overlap" one
    huge region of an untrained model "found" the lesion;
  - `select_merlin_cases.py` is untested: the folder layout of the Merlin Plus
    archives and the column names of `reports_final.xlsx` are assumptions;
  - at 27 minutes per epoch, 1,000 epochs would take about 19 days on the
    laptop: training needs the GPU server.

## 2026-11-15 - Region finder plan, survey and ready-model baseline

- What changed: the plan now starts with a region finder trained in this
  project (nnU-Net, one lesion class, ignore label outside each dataset's
  scope). Survey of methods and data in `docs/research/` (ten literature
  searches, 42 claims checked against primary sources). BLUEPRINT, README,
  ARCHITECTURE and STACK follow the new plan. New: `scripts/run_ready_lesion_models.sh`
  (TotalSegmentator's liver lesion, lung nodule and kidney cyst tasks) and
  `src/region_metrics.py` (predicted regions against expert lesions, lesion by
  lesion, false positives only inside the labeled scope).
- Verification, on KiTS23 case_00023, case_00003 and case_00000 (data kept
  locally), outputs of the three tasks merged:
  - none of the three kidney tumors was found in a useful sense; in
    case_00000 the kidney cyst task marked 0.48 mL, 89% of it inside the
    tumor, covering 5% of the 8.66 mL tumor (IoU 0.05);
  - no false positive inside the kidneys; 3 regions in case_00003 and 2 in
    case_00000 lie outside the kidneys and cannot be judged with KiTS23 labels;
  - the three tasks take 96 to 103 s per case on Apple silicon (mps); the
    first run downloaded about 1.2 GB of weights.
- Notes for next time: KiTS23 becomes training data for the finder, so this
  baseline is a demonstration; the comparison with the finder needs held-out
  test sets.

## 2026-11-15 - Repository created, prototype imported

- What changed: the feasibility prototype of 23 September 2026 and the two
  analysis scripts of 14 November were moved into this repository. Identifiers,
  messages and file names were translated into English
  (`mask_to_mesh.py`, `mesh_fidelity.py`, `organ_metrics.py`, `viewer/index.html`).
  Living docs created: BLUEPRINT, ARCHITECTURE, PROGRESS, STACK.
- Differences from the prototype:
  - the analysis scripts take their input files as arguments instead of a
    fixed folder layout;
  - the viewer takes the model from the `model` query parameter, shows the
    load progress from the real file size, has a generic title and carries the
    notice that it is not for clinical use;
  - in label-map mode the kidney is now named `kidney`, so it gets the kidney
    color in `all.glb`. The geometry is unchanged.
- Verification, on KiTS23 case_00023 and case_00003 (data kept locally):
  - the old and the new meshing script give byte-identical STL files for the
    expert label map of case_00023 (kidney, tumor) and for five organ masks of
    case_00003;
  - `mesh_fidelity.py check` gives -21.8% for the tumor mesh (2.78 mL against
    3.55 mL) and -0.1%, -0.4% and +0.3% for the kidney meshes;
  - `mesh_fidelity.py sweep` gives -25.6% (3.55 mL tumor) and -10.1%
    (11.37 mL tumor) at the smoothing width of 2.5 mm, before Taubin smoothing;
  - `organ_metrics.py` gives Dice 0.930 and 0.936 against the expert kidney
    label, and 99.1% and 93.7% of the tumor voxels labeled as kidney;
  - the viewer loads the exported `all.glb` in a browser.
- Notes for next time:
  - the exported meshes have inverted face winding (the meshing script prints
    negative volumes);
  - the scene with one semi-transparent kidney and its tumor was assembled by
    hand in the prototype and is not in the repository;
  - mesh coordinates ignore the orientation stored in the image header;
  - there are no automated tests yet.
