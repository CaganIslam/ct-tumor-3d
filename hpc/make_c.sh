#!/bin/bash
#SBATCH --job-name=ct3d-make-c
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=../logs/%x-%j.out
set -e
source ~/ct3d/jobs/env.sh
echo "start $(date)"
python ~/ct3d/jobs/make_dataset_c.py
du -sh ~/ct3d/nnunet/preprocessed/Dataset503_RegionFinderMerlin/nnUNetPlans_3d_fullres
echo "done $(date)"
