# GPU-server jobs

Slurm jobs that build, train and test the region finder on the department's GPU server
(8x A40, Slurm with pyxis/enroot containers, 80 GB home quota, home mounted `noexec`).
Every job runs in `nvcr.io/nvidia/pytorch:24.05-py3` and sources `env.sh`, which installs
nnU-Net 2.8.1, TotalSegmentator 2.18.0 and nnInteractive 2.7.0 into the container when they
are missing. Copy this folder to `~/ct3d/jobs` on the server and submit from there
(log files go to `~/ct3d/logs`).

## Order

| Step | Job | Script | What it does |
|---|---|---|---|
| 1 | `setup.sh` | | container and Python packages, TotalSegmentator weights |
| 2 | `dl_msd.sh`, `dl_labels.sh` | | MSD liver scans; expert labels that are not next to the scans |
| 3 | `prep.sh`, `prep_cpu.sh` | `prep_finder_data.py` | per case: download, organ scope (organ masks dilated 10 mm), labels (0 background, 1 lesion, 2 ignore outside the scope), crop to the scope box; the raw scan is deleted after cropping |
| 4 | `preprocess.sh` | `preprocess_finder.py` | RAS orientation, nnU-Net dataset `Dataset501_RegionFinder`, residual encoder M plans, preprocessing case by case (each crop is deleted once its preprocessed copy is written) |
| 5 | `train.sh` | | `nnUNetv2_train 501 3d_fullres 0 -p nnUNetResEncUNetMPlans`, 1000 epochs, resumes with `--c` in 24 h jobs |
| 6 | `test.sh` | `test_finder.py`, `eval_finder.py` | test scans one at a time: TotalSegmentator scope (organ masks dilated 10 mm), its box plus 40 mm, finder, candidates (probability >= 0.25) with their overlap to every reference lesion; FROC afterwards |
| 7 | `loop.sh` | `loop_finder.py`, `eval_loop.py` | zero-click loop: the finder's mask is round 0, a simulated clinician corrects with clicks (nnInteractive); compared with starting from a click |

Variants: `*_b.sh` build and train model B (`Dataset502_TargetOrgans`, adrenal and spleen cases
only, same split); `scan_merlinplus.sh`, `prep_cpu_m.sh`, `make_c.sh` (`make_dataset_c.py`) build
model C (`Dataset503`, model A's data plus Merlin Plus training crops; its labels were most likely flipped, so it
does not count, see `docs/PROGRESS.md`); `test_c.sh`, `test_d.sh`,
`loop_c.sh` are the same jobs in another named container, so two of them can run at once.

## Data rules

- No image, mask, prediction or trained weight is committed. CancerVerse is CC BY-NC-ND 4.0,
  MSWAL and KiTS23 are non-commercial, so models trained on them stay private.
- `splits/` holds the CancerVerse patient split. The Merlin split (`splits/merlin_*`) holds
  Stanford AIMI patient identifiers and is ignored by git (data use agreement).
- `merlin_link.py` reads the dataset link from `~/.merlin_link` on the server and never prints
  it; the link carries an access token and is not shared.
