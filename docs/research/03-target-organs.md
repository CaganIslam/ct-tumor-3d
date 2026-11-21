# Research 3: target organs (adrenal glands and spleen)

Date: 16 November 2026. The region finder is evaluated in CMPE 491 on the
adrenal glands and the spleen: solid organs with public radiologist tumor
masks but few published results. Marks: **[V]** checked against the primary
source, **[G]** reported by a literature sweep only (raw outputs in the project
folder, `research/grok/out/r3-*.md`).

## Why these two

- Solid organs, lesions usually well delineated on CT; TotalSegmentator
  segments both organs, which the scope rule needs.
- The hollow organs of Merlin Plus (stomach, esophagus, duodenum, bladder,
  gallbladder) were left out because their tumors grow from the wall; the
  prostate because its lesions are hardly visible on CT; the uterus moves to
  the follow-up course.

## Data

| Source | Adrenal | Spleen | Access |
|---|---|---|---|
| Merlin Plus tumor masks | 262 **[V]** | 186 **[V]** | masks on Hugging Face (CC BY-NC-ND), in 25 archives of about 2 GB **[V]**; CT scans from Stanford AIMI under the Merlin research use agreement **[V]** |
| Adrenal-ACC-Ki67-Seg | 53 patients, adrenocortical carcinoma **[V]** | - | TCIA, CC BY 4.0, 9.9 GB **[V]** |
| Other public 3D lesion masks | none found **[G]** | none found; RSNA 2023 trauma data has organ masks only **[G]** | - |

Merlin Plus annotated all tumors that the report and an ICD-10 code confirm as
malignant, plus 325 benign tumors; other benign tumors are unannotated
**[V]**. The radiology reports mention many more small lesions than there are
masks: 785 adrenal and 645 splenic lesions under 2 cm **[G]**. In the adrenal
glands most incidental masses are benign adenomas, about 75 to 85% **[G]**,
typically 1.5 to 2.5 cm **[G]**. Focal splenic lesions are found on 0.2 to 2%
of abdominal CT scans and are mostly cysts and hemangiomas **[G]**.

Consequence for training: in Merlin scans whose report mentions an adrenal or
splenic lesion without a mask, the organ is ignored (report-guided scope).

The Merlin license allows non-commercial research only and forbids publishing
any part of the data or derivative works **[V]**: Merlin images, masks and
models trained on them stay out of this repository; public figures use
Adrenal-ACC-Ki67-Seg.

## Ready models and published results

| Model | What it does | Weights |
|---|---|---|
| Merlin-Cancer-Net | nnU-Net, residual encoder L, separate lesion classes for nine organs incl. `adrenal_lesion` and `spleen_lesion`; trained with 423 Merlin Plus training masks **[V]** | Hugging Face, CC BY-NC-ND 4.0 **[V]** |
| Merlin-Cancer-Super | R-Super network on Merlin Plus reports and masks; decides "tumor present" by predicted lesion volume in the organ, suggested thresholds in mm3: adrenal 510 (best balanced accuracy), spleen 820 **[V]** | Hugging Face, CC BY-NC-ND 4.0 **[V]** |
| TotalSegmentator, VISTA3D | adrenal and spleen as organs; no adrenal or splenic lesion class **[G]** | public |

Merlin Plus paper: models trained on the ULS and FLARE data could not
accurately detect or segment tumors in the nine organs **[V]**. Its table
reports for R-Super, internal test (591 scans): adrenal sensitivity 83,
specificity 96, Dice 41; spleen 86, 77, Dice 25; inter-reader Dice of about 58
(adrenal) and 63 (spleen) **[G]**. Which Merlin scans the released models were
trained on is not stated; a fair comparison is possible on Adrenal-ACC-Ki67-Seg,
which they have not seen **[G]**.

Adrenal lesion detectors in clinical journals (2022 to 2026) report
sensitivities around 85 to 95% at specificities around 90%, mostly on private
data and without public weights **[G]**. For the spleen I found no published
voxel-level lesion segmentation apart from Merlin Plus **[G]**.

## Evaluation plan

- Held-out Merlin Plus scans per organ, split by the official Merlin split;
  false positives counted inside the organ, only in scans whose report
  mentions no other lesion there.
- Adrenal-ACC-Ki67-Seg as the external adrenal test, also against the
  Merlin Plus models.
- Detection at the organ level as in Merlin Plus (lesion volume above a
  threshold) and at the lesion level (FROC).
