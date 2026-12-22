# Progress log

> The project's memory: what has been done. Newest first.
> **Append an entry after every issue / PR / milestone.** One short bullet block each.

<!-- Template for an entry:

## YYYY-MM-DD - <short title>
- Issue: #N  ·  PR: #M  ·  Milestone: <name>
- What changed: <one or two plain lines>
- Notes for next time: <anything that will save future-you time>
-->

## 2026-12-22 - End of the first term: documents checked

- What changed:
  - README links the video;
  - BLUEPRINT describes the end of the term: which decisions were taken, what happened to the risks, what is open for the
    follow-up course. Before, it still listed the plans of November;
  - references to files that are not in the repository are gone;
  - small fixes: a session approved at round 0 now stores its real round limit, a click on an empty diameter does nothing,
    four docstrings match the code.
- Verification: 35 tests pass, every link opens. The code behind the reported numbers was read again; no number changed.

## 2026-12-22 - Regions with a curved shape are shown, and the click test runs up to the 3D model

- What changed:
  - The finder decided from the centre of a region whether it touches an organ. The centre of a curved region can lie
    outside the region, and then the page did not show it. `src/candidates.py` now measures the share of the region itself
    (with a test).
  - In the 52 Adrenal-ACC patients 47 regions had a wrong value; two of them were large enough to be shown: patient 009
    (55.6 mL, in the wrong place) and patient 029 (4.6 mL, also wrong). The released suggestions are corrected in v1.1.
  - `src/review_loop.py` also stores the clicks, builds the 3D model of the corrected outline and measures the distance
    between the two surfaces.
- Result of the new run at Dice 0.85 (52 tumors, at most five clicks; this replaces the first run of "The review page redone for a doctor"):
  - unchanged: 36 ready with no correction click, 49 within five, 0.65 clicks on average against 1.52 from an empty scan;
  - 29 of the 36 were ready as the page opened (30 before), 7 after an untick; 28 unticks in 20 patients; 1.19 if every
    untick counts as a click (1.15 before). With unticks counted the suggestion is better in 27, equal in 15 and worse in
    10 tumors;
  - all 52 outlines became a 3D model; volume within 0.36%; 51 surfaces closed, in patient 006 the surface touches itself
    along one edge; mean distance between model and outline 0.86 mm (median over the patients).
- The same test with the stricter limit of Dice 0.90 (`--accept 0.9`): 20 of 52 ready with no click, 46 within five (45 from an
  empty scan), 1.60 clicks on average against 2.27, and 2.13 if every untick counts as a click.

## 2026-12-22 - Model C does not count

- What changed: `hpc/prep_finder_data.py` now turns every mask to the voxel order of its scan (`mask_like`, with a test).
- Why: on the Merlin Plus crops of its own validation set, model C reaches a mean Dice of 0.05, and 32 of 53 are zero. In
  28 of them it marks something that does not touch the label at all. Model A, which never saw Merlin scans, finds half of
  the Merlin test tumors. The training labels were read without comparing their orientation with the scan; the test script
  turns both to RAS. So the Merlin training labels were most likely flipped. Not confirmed yet: the crops are deleted, the
  masks are on the GPU server.
- Models A and B are not affected: they saw no Merlin data, their validation Dice on CancerVerse is 0.62 and 0.66, and
  the tests turn scan and mask to the same orientation.
- Next: check the orientation of the Merlin Plus files on the server, then train C again.

## 2026-12-22 - The repository runs from a fresh clone

- Issue: #9
- What changed:
  - README rewritten: what it does, five steps from the clone to the review page, results, limits. The commands behind the
    numbers moved to `docs/REPRODUCE.md`;
  - one environment: TotalSegmentator is in `requirements.txt`; its command and the device are found by themselves
    (`src/organ_context.py`);
  - release v1.0 holds the finder's suggestions for the 52 usable Adrenal-ACC patients. The trained finder stays private
    (license of its training data);
  - `src/new_case.py` works without a trained finder: the scan opens without suggestions and the page says so.
- Verification: in an empty folder with a new environment, following the README with two patients: 33 tests pass, organ masks,
  3D models and rounds in under 2 minutes, the page opens with the released suggestions; a scan without labels opens with
  "No suggestion", one click outlines the tumor (194 mL, 2.5 s) and `Confirm` writes the mask and a closed mesh.

## 2026-12-22 - The review page redone for a doctor

- Issue: #12
- What changed:
  - `viewer/review.html` rewritten: one large axial slice, the outline and the
    longest diameter drawn on it, and one panel with the 3D model, the
    suggestions, the two measurements and `Confirm`. Scores, model names, window
    presets and the worklist column are gone; the patient list is a menu;
  - the slices follow the radiological convention (patient's right on the left);
    the old page had them the other way round;
  - `src/review_server.py`: the side of each suggestion (right or left of the
    scan's middle), the slices the mask covers, the volume of each suggestion, a
    3D preview after every change, and `resume`: editing a confirmed case goes on
    from its mask (before, it started again from the suggestion and the
    corrections were lost).
- Verification:
  - 31 tests pass, with new ones for the side, the slice range, the preview and
    `resume`;
  - in headless Chrome with the click model: add, undo, confirm, edit, next
    patient and reopen on 001, 015, 045 and 050; through the API, one remove
    click raised the Dice of 007 from 0.79 to 0.83 and of 021 from 0.79 to 0.89; the clinician session at
    1280 x 720 with its form;
  - over the 52 Adrenal-ACC cases the side from the scan's middle, from the
    kidneys and from the adrenal glands is the same.
- Correction of the zero-click result of 2026-12-01:
  - `hpc/loop_finder.py` scored only the part of a tumor inside the crop around
    the organ masks. 18 of the 52 Adrenal-ACC tumors reach out of it by more
    than 1%, 7 by more than half, and 042 lies fully outside (hence "51
    tumours"). On CancerVerse 5 of 158 tumors are cut;
  - `src/review_loop.py` repeats it on the whole scan, on the whole tumor, with
    the suggestions the page ticks: 36 of 52 reach Dice 0.85 without a
    correction click (30 as the page opens, 6 after a wrong suggestion is
    unticked; 29 and 7 in the newer run above), 0.65 clicks on average against 1.52 from an empty scan, 49 of 52
    within five clicks in both arms. Use these numbers, not 38 of 51, 0.98 and
    1.80;
  - CancerVerse without the 5 cut tumors: 15 of 153 without a click, 53 after
    five, 4.56 clicks on average against 4.79.
- Notes for next time:
  - a remove click on the exact spot of an earlier add click changes nothing in
    nnInteractive; the page says so and asks for another spot;
  - the 158 CancerVerse tumors of the loop come from the 111 test patients only,
    none of them in the training list.

## 2026-12-21 - Ready for a clinician session

- Issue: #12
- What changed:
  - `--doctor` on the review server (`scripts/review.sh --doctor`): five cases
    in a fixed order (`viewer/doctor_worklist.txt`), the expert mask, its mesh
    and every Dice stay on the server (still in the logs), a feedback form
    saved to `<review>/feedback/`; `src/review_summary.py` sums up a session;
  - longest axial diameter of the lesion (`src/measure.py`, RECIST long axis,
    edge to edge) next to the volume, with a jump to the measured slice;
  - 3D: organs dimmer, the lesion bright, an organ toggle and an enlarged view;
    an accepted lesion mesh shows again when the case is reopened;
  - NiiVue 0.69.0 and its modules in `viewer/vendor/` (2.4 MB, licenses
    included), served by the review server: the page works offline;
  - `docs/CLINICIAN-SESSION.md`: checklist, the five cases and why, questions.
- Verification: 26 tests pass; in Chrome (without the click model, the Mac GPU
  was busy) the session page loaded NiiVue only from the laptop, hid the
  reference (404 for its mask and mesh, no Dice in any response), measured
  80.8 mm for ACC 041, built the bright lesion mesh and saved the form.
- Notes for next time:
  - the cases were picked from the finder output and the server's loop results
    (finder Dice 0.94, 0.89, 0.35 with a wrong proposal, a miss, 0.95);
  - with the click model on MPS (ACC 002 through the API): open, add click
    (1.5 s), undo and accept worked in the session mode, the long axis followed
    the mask (86.0 mm, then 75.3 mm) and no response carried a Dice.

## 2026-12-13 - Clinician review page and the finder on the laptop

- Issue: #12
- What changed:
  - `src/finder.py`: the trained finder on one CT on the laptop (MPS), or from
    a probability map of the server (`hpc/test_finder.py --save-prob`); writes
    the round-0 mask, the probability map and the ranked candidates;
  - `src/review_server.py`, `viewer/review.html`: worklist, slices with window
    presets, finder proposals, add and remove clicks with nnInteractive, undo,
    3D view, accept with the lesion mesh; every action logged with its time;
  - `src/new_case.py`: a scan without labels goes the whole way (organ masks,
    organ meshes, finder) into the worklist.
- Verification:
  - `tests/test_finder_orientation.py`: orientation round trip and the scope on the RAS
    grid; 20 tests pass;
  - Adrenal_Ki67_Seg_001 on the laptop: the finder took 43 s without
    mirroring and found the main lesion (190 mL, score 0.9998; 199 mL on the
    server with mirroring);
  - on the page: start from the kept proposals (Dice 0.906 against the
    reference, no click), one add click (0.940, 2.6 s), accept: mesh 194.3 mL,
    -0.02% from the mask, closed;
  - `new_case.py` on the CT of Adrenal_Ki67_Seg_002 as an unlabeled scan:
    organs 35 s, finder 35 s; main proposal 126.0 mL (125.6 mL on the server);
  - all 52 Adrenal-ACC cases on the laptop (median 22 s per case, no
    mirroring): main lesion found in 48 of 52 (score >= 0.5, IoU >= 0.1),
    mean Dice 0.867 where found. The server test found 46 with Dice 0.83; the
    laptop run takes its organ box from the full TotalSegmentator masks of the
    case folder instead of the fast model, so the crops differ; the server
    numbers stay the reported test.
- Notes for next time:
  - the finder also marks lesions of other organs (it was trained on them), so
    the page lists only proposals in the adrenal or spleen region (at least
    0.1 mL) and checks those with a score of 50% and at least 0.5 mL;
  - FastAPI request models must be at module level when the module uses
    `from __future__ import annotations`, or the body is read as a query.

## 2026-12-01 - Region finder trained and tested on the GPU server

- Issue: #1, #2, #3, #7, #9
- What changed:
  - `hpc/`: Slurm jobs for data preparation, preprocessing within the 80 GB
    quota, training, tests and the zero-click loop (`hpc/README.md`);
  - model A (`Dataset501_RegionFinder`): 1,550 scans (KiTS23 489, MSWAL 484,
    CancerVerse 446 with adrenal or splenic tumours, MSD liver 131), residual
    encoder M, fold 0, 1000 epochs; validation Dice 0.705;
  - model B: the CancerVerse cases only, same split; model C: model A's data
    plus 273 Merlin Plus training crops.
- Verification (main lesion per patient, score >= 0.5, IoU >= 0.1):
  - Adrenal-ACC-Ki67-Seg, external: A finds 46 of 52 (Dice 0.83), B 36 of 52
    (Dice 0.55); A finds 10 that B misses and B none that A misses (McNemar
    p = 0.002);
  - CancerVerse test: adrenal 46 (A) vs 47 (B) of 83; spleen 19 vs 13 of 28,
    false positives per scan in the spleen scope 0.78 vs 0.26;
  - Merlin Plus test (129 scans): adrenal 39 (A) vs 38 (B) of 78; spleen 30
    vs 16 of 51 (p = 0.0005); model C is not a valid comparison (see 2026-12-22);
  - zero-click loop on Adrenal-ACC (51 tumours, nnInteractive, up to five
    clicks): 38 reach Dice 0.85 without a click; 0.98 clicks per tumour on
    average against 1.80 when the loop starts from a click (corrected on
    2026-12-22: 36 of 52, 0.65 and 1.52);
  - lesions below 5 mL stay weak: on CancerVerse the finder alone reaches a
    Dice of 0.26 on them.
- Notes for next time:
  - lesions of other organs in the training data help on other hospitals'
    scans, not on the same source; the gain is from data, not architecture (#8);
  - named containers do not reliably survive between jobs; `env.sh` reinstalls
    the packages when they are missing.

## 2026-11-21 - Correction loop end to end on Adrenal-ACC-Ki67-Seg

- What changed:
  - `prompts.py`, `promptable.py`, `session.py`: prompt record, simulated
    clinician, nnInteractive behind the model interface, and the loop that
    stores every round (ADR 2);
  - `organ_context.py`: TotalSegmentator masks of six organs, and the overlap
    and distance of the region to each organ;
  - `run_pipeline.py`, `scripts/run_pipeline.sh`: batch run with one manifest
    per case, resumable step by step; `--finder-dir` takes the candidates of the
    region finder as round 0;
  - `evaluation.py`, `viewer/cases.html`: summary of a batch run and a page that
    lists the cases; the viewer shows the measurements of a case and turns
    models in scanner coordinates (RAS) to a front view;
  - `scripts/download_adrenal_acc.py`, `scripts/convert_adrenal_acc.py`;
  - `mask_to_mesh.py`, two fixes: (1) the mesh is built without trimesh's vertex
    merging; merging the near-duplicate vertices of marching cubes left
    degenerate faces, Taubin smoothing threw those vertices up to 250 mm away
    and the mesh was no longer closed (liver in 17 of 52 cases, the lesion in
    5); (2) a structure that reaches the edge of the scan is padded with empty
    voxels, so its surface is closed there;
  - `tests/`: 18 tests (prompt simulator, loop and finder review with a toy
    model, organ relations, mesh volume and closed meshes, scanner frame).
- Verification, 52 of the 53 cases (014 is left out: its mask frames do not
  lie on the CT slices), laptop GPU:
  - every case went through all four steps without an error;
  - accepted by the simulated clinician (Dice of at least 0.90 within five
    rounds): 45 of 52; 25 after the first click, 12 after one correction, 5
    after two, 2 after three, 1 after four; mean Dice 0.820 after round 1 and
    0.910 for the kept masks;
  - not accepted: 003 (0.641; fragmented expert mask), 037 (0.772), 018
    (0.818), 023, 049, 016 and 040 (0.885 to 0.893); the best round is kept;
  - 3 of 60 corrections lowered Dice by more than 0.01;
  - one round takes a median of 1.44 s (90th percentile 4.7 s, whole volume);
    the organ masks take a median of 24 s per case;
  - all 342 exported meshes are closed; every lesion mesh is within 0.51% of
    its mask volume (target 5%); three adrenal gland meshes below 0.2 mL
    deviate by 6.6% to 13.5%;
  - round 1 was compared with an independent run of the same model and click
    in the CMPE 537 project: identical click in 52 of 52 cases, Dice within
    0.004;
  - round 0 was checked with nnInteractive on synthetic candidates of one case
    (`scripts/check_finder_slot.py`): the candidate on the lesion was kept, the
    one outside rejected, and the loop went from Dice 0.68 to 0.90;
  - the region touches the liver in 25 cases, a kidney in 43, the spleen in
    19 and an adrenal gland mask in 27; TotalSegmentator finds no left adrenal
    gland in 17 cases and no right one in 5 (fewer than 50 voxels).
- Notes for next time:
  - the simulated clinician sees the expert mask, so the number of rounds is an
    estimate of the effort; clicks by hand are still to be done;
  - a second GPU job on the laptop stalls both; the batch run can be stopped
    and resumed;
  - the mesh failure did not show in the volume numbers (deviation below
    0.1%), only in the picture and in `is_watertight`; the manifest now stores
    both checks for every structure;
  - no synthetic shape reproduced the vertex-merging failure, so the tests
    check closed meshes but would not have caught it; the batch summary does.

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
