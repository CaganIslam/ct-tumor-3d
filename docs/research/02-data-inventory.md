# Research 2: data inventory

Date: 15 November 2026. Public CT data for the general region finder: what to
train on, what to test on, and where to find lesion-free scans. Marks: **[V]**
checked against the primary source, **[G]** reported by the sweep only. No data
goes into this repository; datasets keep their own licenses, most of them
non-commercial, which fits an academic project.

## Training, first round (v0)

Scope is the part of the scan where the dataset labels every lesion; everything
outside it becomes the ignore label (see research 1).

| Dataset | Lesions labeled | Scope | Cases | Size | License | Access |
|---|---|---|---|---|---|---|
| MSWAL | gallstone, kidney stone, liver tumor and cyst, kidney tumor and cyst, pancreatic cancer | liver, kidneys, gallbladder, pancreas | 484 public (paper: 694 patients, 5,212 lesions) **[V]** | 34.9 GB **[V]** | CC BY-NC 4.0 **[V]** | Hugging Face, open |
| KiTS23 | kidney tumor, cyst | kidneys | 489 **[V]** | not stated | CC BY-NC-SA 4.0 **[V]** | `kits23_download_data` **[V]** |
| MSD Task03 Liver (same cases as LiTS) | liver tumor | liver | 131 **[V]** | 28.9 GB **[V]** | CC BY-SA 4.0 **[V]** | direct |
| MSD Task08 Hepatic Vessel | liver tumor | liver | 303 **[V]** | 9.3 GB **[V]** | CC BY-SA 4.0 | direct |
| MSD Task07 Pancreas | pancreatic tumor | pancreas | 282 **[V]** | 12.3 GB **[V]** | CC BY-SA 4.0 | direct |
| MSD Task10 Colon | colon cancer primary | colon | 126 **[V]** | 6.2 GB **[V]** | CC BY-SA 4.0 | direct |
| MSD Task06 Lung | lung tumor | lungs | 64 **[V]** | 9.2 GB **[V]** | CC BY-SA 4.0 | direct |
| WAW-TACE | hepatocellular carcinoma (377 masks) | liver | 233 patients, multiphase **[V]** | about 47 GB **[V]** | CC BY 4.0 **[V]** | Zenodo |
| LIDC-IDRI | lung nodules, up to 4 readers | lungs | 1,018 scans **[V]** | 133 GB, DICOM **[V]** | CC BY 3.0 **[V]** | TCIA |
| CT Lymph Nodes (NIH) | enlarged lymph nodes (983) | to decide | 176 **[V]** | 58.4 GB **[V]** | CC BY 3.0 **[V]** | TCIA |

Order of download: MSWAL, MSD (five tasks), KiTS23, then WAW-TACE, LIDC-IDRI
and CT Lymph Nodes. The first group is about 100 GB plus KiTS23. Downloads go to
the GPU server where training runs, not to the laptop.

## Larger pools for a second round

| Dataset | What it adds | Size | License | Caveat |
|---|---|---|---|---|
| AbdomenAtlas 3.0 | 9,262 CTs, 3,955 with liver, kidney or pancreas tumors **[V]** | 585.5 GB **[V]** | CC BY-NC-SA 4.0 **[V]** | tumor masks AI-made, then revised by radiologists **[V]** |
| FLARE PancancerCTSeg (FLARE 2026 Task 1) | about 17,500 cancer CTs, many tumor types **[V]** | about 2.0 TB; labeled part about 862 GB **[V]** | CC BY-NC 4.0, stricter for some sources **[V]** | only the primary lesion is labeled **[V]**; gated |
| PANORAMA | 2,238 pancreas CTs, 676 with cancer **[V]** | not stated | CC BY-NC 4.0 **[V]** | only 482 manual masks; non-cancer pancreatic lesions unlabeled **[V]** |
| ULS23 | lesion crops from many organs, including bone **[V]** | about 238 GB **[V]** | CC BY-NC-SA 4.0 **[V]** | crops, not whole scans; only about 7k of 38,693 lesions are fully 3D **[V]** |
| Merlin Plus | tumors in spleen, bladder, gallbladder, esophagus, stomach, duodenum, uterus, prostate, adrenal (1,153 masks) **[V]** | masks 53 GB **[G]** | masks CC BY-NC-ND **[V]** | the CT scans need the Stanford data use agreement **[V]**; planned for CMPE 492 |

## Test sets (never used for training)

| Test set | Why | Cases | License | Note |
|---|---|---|---|---|
| DeepLesion manual 3D test set | the only public set where a radiologist boxed **every** lesion in 3D, whole body, all types | 1,000 sub-volumes (200 val, 800 test), 5,447 lesions, 618 patients **[V]** | repository has no license file **[V]** | needs DeepLesion images from the NIH (size about 221 GB **[G]**); ULS23 trained on DeepLesion crops **[V]** and LesionLocator lists DeepLesion in its fine-tuning data **[G]**, so their scores here are not clean |
| Adrenal-ACC-Ki67-Seg | clean for all ready models | 53 **[V]** | CC BY 4.0, 9.9 GB **[V]** | shared with CMPE 537 |
| HCC-TACE-Seg | clean | 105 patients (65 used in RadioActive) **[V]** | CC BY 4.0, 28.6 GB **[V]** | shared with CMPE 537 |
| RIDER Lung CT | clean | 32 patients, 58 scans **[V]** | CC BY 4.0, 43 GB **[V]** | shared with CMPE 537 |
| LNQ2023 (Mediastinal-Lymph-Node-SEG) | clean | 513 scans; only validation and test are fully labeled **[V]** | CC BY 4.0, 35.3 GB **[V]** | use the fully labeled part |
| MSWAL held-out fold | fully labeled abdomen, seven types | part of the 484 | as above | internal test |

On the four clean sets only the target lesion type is labeled, so they measure
sensitivity; false positives are counted only on the DeepLesion set and the
MSWAL fold. Colorectal-Liver-Metastases is not clean: VISTA3D and ULS+ trained on
it **[G]**.

## Lesion-free scans, for "no region found"

| Source | Lesion-free scans | How defined | License |
|---|---|---|---|
| CHAOS CT | 40 healthy liver donors **[V]** | donor screening | CC BY-NC-SA 4.0 **[V]** |
| NIH Pancreas-CT | 80: kidney donors and patients without major abdominal pathology **[V]** | radiologist selection | CC BY 3.0, 9.95 GB **[V]** |
| TotalSegmentator dataset | v1 paper: 404 of 1,204 without pathology **[V]** | radiology reports; field in `meta.csv` | CC BY 4.0, 23.6 GB **[V]** |
| CT-RATE-AD (chest) | 4,565 volumes from 2,889 scans **[V]** | none of 18 report labels | CC BY-NC-SA 4.0, gated **[V]** |
| autoPET FDG | 513 studies without PET-positive tumor **[V]** | PET negative; the CT can still show lesions | defaced copy CC BY 4.0, about 419 GB **[V]** |

Public "normal" CTs are rare and still contain incidental findings; a held-out
set should be re-read before it is trusted.

## Gaps

- **Bone:** only ULS23 crops; no whole-scan bone lesion masks in the list.
- **Head and neck, brain:** tumor data exists (HECKTOR, HNSCC) but mostly under
  restricted access; brain hemorrhage sets are a different problem **[G]**.
- **The intended target organs** (gallbladder, uterus, spleen, esophagus,
  bladder) depend on Merlin Plus and its data use agreement.

## Download plan for the GPU server (not run yet)

Order and commands; sizes from the table above. Nothing here is downloaded to
the laptop.

1. **MSWAL** (34.9 GB): `hf download zhaodongwu/MSWAL --repo-type dataset --local-dir data/MSWAL`
2. **Medical Segmentation Decathlon**, tasks 3, 6, 7, 8 and 10 (about 66 GB):
   `wget https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar` and the
   same for `Task06_Lung`, `Task07_Pancreas`, `Task08_HepaticVessel`, `Task10_Colon`.
3. **KiTS23**: `pip install git+https://github.com/neheller/kits23` then `kits23_download_data`.
4. **Merlin Plus masks** (25 archives of about 2 GB): `hf download AbdomenAtlas/MerlinPlus
   --repo-type dataset --local-dir data/MerlinPlusCompressed`, then the repository's
   `unzip.sh`. The manifest maps cases to archives but not to organs, so all
   archives are needed to find the cases with adrenal and splenic tumor masks.
5. **Merlin CT scans** of those cases only: the download link comes from the
   Stanford AIMI page after accepting the research use agreement (pressing
   Download there accepts it); then `azcopy cp "<link>" data/Merlin --list-of-files cases.txt`.
   The link must not be shared or stored in this repository.
6. **Adrenal-ACC-Ki67-Seg** (9.9 GB): from the Imaging Data Commons, as the
   RadioActive benchmark scripts do (`MIC-DKFZ/radioactive`, `download_all_datasets.py`).
7. Later: LIDC-IDRI, CT Lymph Nodes, the DeepLesion images for its 3D test set,
   AbdomenAtlas 3.0, FLARE pan-cancer.
