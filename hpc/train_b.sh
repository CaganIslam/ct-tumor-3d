#!/bin/bash
#SBATCH --job-name=ct3d-train-b
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d_b
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem-per-gpu=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=../logs/%x-%j.out
# Region finder, nnU-Net 3d_fullres with the residual encoder M preset, one fold.
# Jobs are chained in 24-hour pieces; --c continues from the latest checkpoint (nnU-Net saves one
# every 50 epochs) and starts a new training when there is none yet.
# Usage: sbatch train.sh [fold] [dataset id] [extra nnUNetv2_train arguments]
#        test: sbatch --time=00:40:00 train.sh 0 902 -tr nnUNetTrainer_5epochs
set -e
fold=${1:-0}
ds=${2:-501}
shift 2 2>/dev/null || shift $#
source ~/ct3d/jobs/env.sh
export nnUNet_n_proc_DA=10
echo "start $(date), fold $fold, GPU $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
nnUNetv2_train "$ds" 3d_fullres "$fold" -p nnUNetResEncUNetMPlans --c "$@"
echo "done $(date)"
