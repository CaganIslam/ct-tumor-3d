#!/bin/bash
#SBATCH --job-name=ct3d-test
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d_d
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=12:00:00
#SBATCH --output=../logs/%x-%j.out
# Usage: sbatch --job-name=test-A-cv test.sh --set cancerverse --ids ~/ct3d/jobs/cancerverse_test_ids.txt \
#            --model-dir <results>/Dataset501_RegionFinder/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres \
#            --out ~/ct3d/test/A/cancerverse [--limit 3]
set -e
source ~/ct3d/jobs/env.sh
echo "start $(date), GPU $CUDA_VISIBLE_DEVICES"
python ~/ct3d/jobs/test_finder.py "$@"
echo "done $(date)"
