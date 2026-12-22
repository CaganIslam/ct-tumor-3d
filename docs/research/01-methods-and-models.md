# Research 1: methods and models for a general region finder

Date: 15 November 2026. Question: how do we build a model that marks any
abnormal focal region in a 3D CT scan (tumor, cyst, nodule, metastasis, stone,
enlarged lymph node) as one class, without naming its type, and which ready
models do we compare against or reuse?

Method: ten literature and market sweeps with Grok (the raw outputs are
not in this repository), then 42 decision-critical
claims checked against primary sources (dataset pages, Hugging Face, Zenodo,
GitHub, TCIA, arXiv): 32 confirmed, 9 partly correct and corrected below, 1 not
verifiable. Marks used here: **[V]** checked against the primary source,
**[G]** reported by the sweep only.

## Bottom line

1. **No public model segments focal lesions of all types as 3D masks without a
   prompt.** The closest work treats lesions as one class but covers only part
   of the problem: the FLARE pan-cancer models segment cancers (abdomen in
   2023, whole body in 2024) **[V]**, and the universal lesion detectors trained
   on DeepLesion (MULAN, LENS, A3D) mark lesions of many types with boxes
   **[G]**. Other research models label whole scans (Merlin, Pillar-0) or need
   a class name or a click (VISTA3D, SAT, LesionLocator) **[G]**. Cleared
   commercial products work from fixed finding lists according to the sweep
   (for example Aidoc's body CT triage with 14 findings) **[G]**.
2. **The closest public work is the FLARE pan-cancer track.** FLARE 2023
   (abdomen): 4,000 training scans, all lesions one class, winner lesion Dice
   64.9% on the hidden test **[V]**. FLARE 2024 Task 1 (whole body): 10,000+
   training scans where only the primary lesion is labeled, test with all
   lesions labeled and also healthy cases **[V]**.
3. **The main technical problem is missing labels.** Each public dataset labels
   only some lesions. Merged naively, unlabeled lesions become background and
   teach the model to ignore them. Every paper on multi-dataset training names
   this as the failure mode **[G]**.
4. **Decision: nnU-Net v2, one foreground class, with an "ignore" region
   outside the part of each scan where that dataset labels every lesion.**
   nnU-Net computes the loss only on annotated voxels when an ignore label is
   used **[V]**, and its maintainers say this works when you know where
   annotations are missing **[V]**. We know: outside the organs each dataset
   annotates.
5. **Training from healthy scans only (anomaly detection) is not the main
   path.** Supervised models are far ahead on real lesions **[V]**.

## How the region finder will be trained

**Label scheme per training case.** 0 = background inside the annotated scope,
1 = region (any lesion), 2 = ignore (outside the scope). The scope is the union
of the organs the dataset annotates completely, taken from TotalSegmentator
masks and dilated by a margin so that lesions bulging out of the organ stay
inside it. A lesion voxel is always 1, even outside the scope. nnU-Net requires
the ignore label to be the highest label value and to be named `ignore` in
`dataset.json` **[V]**.

Example scopes: KiTS23 = kidneys; MSD Liver and Hepatic Vessel = liver;
MSD Pancreas = pancreas; MSWAL = liver, kidneys, gallbladder and pancreas;
LIDC-IDRI = lungs.

**Why not the alternatives**

| Option | Verdict | Reason |
|---|---|---|
| Merge all lesion labels and treat the rest as background | rejected | the documented failure mode above |
| MultiTalent (per-class sigmoid with masked loss) | not needed | solves missing *classes*; we have one class and missing *regions*. The paper version runs on nnU-Net v1 with non-commercial weights; the nnU-Net v2 branch has no released weights **[V]** |
| DoDNet, CLIP-Driven Universal Model | not needed | same reason; built outside nnU-Net **[G]** |
| Anomaly detection trained on healthy scans | rejected as main path | liver tumors: PatchCore 15.97, f-AnoGAN 19.00, VAE 24.63 Dice vs 57.51 supervised **[V]**; kidney lesions: diffusion 0.07-0.12 vs nnU-Net 0.68 **[V]** |
| Synthetic tumors pasted into healthy organs | keep as a later add-on | trained only on synthetic liver tumors, Dice 59.81 vs 57.63 with real labels **[V]** |
| Pseudo-labels for unlabeled lesions from ready models | keep as a second round | used by VISTA3D and AbdomenAtlas **[G]** |

**Architecture and compute.** nnU-Net ResEnc presets **[V]**:

| Preset | GPU memory | One training run on an A100 | LiTS / KiTS Dice in the 2024 fair benchmark |
|---|---|---|---|
| default nnU-Net | 7.7 GB | about 9 h | 80.09 / 86.04 |
| ResEnc M | 9-11 GB | about 12 h | - |
| ResEnc L | 24 GB | about 35 h | 81.60 / 88.17 |
| ResEnc XL | 40 GB | about 66 h | - |

Plan: iterate with ResEnc M on one fold, train the final model with ResEnc L.
Training on the Mac is not an option: the nnU-Net maintainer writes "We cannot
recommend training on these systems. Even inference is a stretch." **[V]**
A GPU server (department server or TRUBA) is required before this step.

## Ready models: baselines and the doctor step

| Model | Role for us | Prompt | Weights and license | Notes |
|---|---|---|---|---|
| TotalSegmentator `liver_lesions`, `lung_nodules`, `kidney_cysts` | automatic baseline (union of the three) | none | open tasks, installed locally **[V]** | only these lesion types; no kidney tumor task **[V]** |
| VISTA3D (NV-Segment-CT) | automatic baseline | class prompt, clicks | NVIDIA Open Model License; the MONAI bundle weights are non-commercial **[V]** | lesion classes (lung, pancreatic, hepatic tumor, colon primaries, kidney cyst and mass, liver tumor, bone lesion) are excluded from the default "everything" mode and must be requested one by one **[V]** |
| ULS+ | doctor click step | click-centered 128x128x64 crop | Hugging Face says CC BY-NC-SA, Zenodo says CC BY-SA; treat as non-commercial **[V]** | ULS23 test Dice 0.78 vs 0.74 for the ULS23 baseline; nnU-Net ResEnc L **[V]** |
| ULS23 baseline | doctor click step | click-centered 256x256x128 crop | CC BY 4.0, nnU-Net v2 **[V]** | test Dice 0.703 **[V]** |
| LesionLocator | doctor click and box step | point or 3D box | code GPL-3.0, weights CC BY-NC-SA, 14.1 GB, runs on Apple silicon with `-device mps` **[V]** | point 79.71, box 83.26 mean Dice on six held-out sets **[V]** |
| nnInteractive | doctor step, reference | point, box, scribble, lasso | made for an NVIDIA GPU; it also ran on Apple silicon here | compared in a separate course project (CMPE 537) |

The comparison of the promptable models belongs to that course project; this
project reuses its result.

## How we will measure

- **Detection, the main number:** lesion-level sensitivity at a fixed number of
  false positives per scan (FROC). A hit is a predicted region that overlaps a
  reference lesion; PANORAMA uses 3D IoU of at least 0.15 and `picai_eval`
  implements it **[G]**. DeepLesion's fully labeled test set ships its own
  evaluation code **[V]**.
- **Shape:** Dice of each detected lesion, and the mesh volume deviation that
  the repository already measures.
- **"No region found" (last stage):** a scan-level score (for example the
  highest voxel probability), with the threshold fixed on validation data at a
  target specificity. PANDA fixed it at 99% specificity in cross-validation
  **[V]**. This needs lesion-free scans (see the data inventory).

## Risks

- Lesion types that a dataset leaves unlabeled inside its own scope (for
  example liver cysts in a liver tumor set) still count as background.
  Mitigation: pseudo-labels from ready models, or a narrower scope.
- Weak coverage of bone, head and neck and brain lesions (see the inventory).
- GPU access is the blocking dependency for training.
- One FLARE 2024 claim from the sweep (plain nnU-Net at 15.6% validation Dice)
  could not be verified; the public leaderboard shows 0.36 for that team. It is
  not used.
