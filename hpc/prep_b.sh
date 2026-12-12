#!/bin/bash
#SBATCH --job-name=ct3d-prep
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d_b
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=40G
#SBATCH --time=12:00:00
#SBATCH --output=../logs/%x-%j.out
# Usage: sbatch --job-name=prep-mswal prep.sh --dataset mswal [--limit 5] [--src DIR] [--ids FILE]
set -e
source ~/ct3d/jobs/env.sh
echo "start $(date) on $(hostname), GPU $CUDA_VISIBLE_DEVICES"
python ~/ct3d/jobs/prep_finder_data.py --out ~/ct3d/data/finder "$@"
echo "done $(date)"
du -sh ~/ct3d/data/finder/* 2>/dev/null
