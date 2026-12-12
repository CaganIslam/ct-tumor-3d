#!/bin/bash
#SBATCH --job-name=ct3d-prep-cpu
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d_m
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=../logs/%x-%j.out
# Same as prep.sh without a GPU, for datasets whose scope comes from the expert organ label
# (KiTS23, MSD liver, MSD pancreas). Usage: sbatch --job-name=prep-kits23 prep_cpu.sh --dataset kits23 --src DIR
set -e
source ~/ct3d/jobs/env.sh
echo "start $(date)"
python ~/ct3d/jobs/prep_finder_data.py --out ~/ct3d/data/finder "$@"
echo "done $(date)"
du -sh ~/ct3d/data/finder/* 2>/dev/null
