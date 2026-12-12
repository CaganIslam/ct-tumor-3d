#!/bin/bash
#SBATCH --job-name=ct3d-scan-merlinplus
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=../logs/%x-%j.out
# Streams the 25 Merlin Plus mask archives (53 GB) and keeps only the tumour masks (and adrenal/spleen
# organ masks of the target cases). Masks are CC BY-NC-ND-like ("other" licence): never into the repo.
set -e
echo "start $(date)"
python3 ~/ct3d/jobs/scan_merlinplus.py ~/ct3d/labels/merlinplus
du -sh ~/ct3d/labels/merlinplus
echo "done $(date)"
