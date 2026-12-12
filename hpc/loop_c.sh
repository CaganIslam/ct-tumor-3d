#!/bin/bash
#SBATCH --job-name=ct3d-loop
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d_c
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=12:00:00
#SBATCH --output=../logs/%x-%j.out
# Usage: sbatch --job-name=loop-A-cv loop.sh --set cancerverse --ids FILE --model-dir DIR --out DIR [--limit 2]
#        setup only (downloads the nnInteractive weights once): sbatch --job-name=nni-setup loop.sh --setup
set -e
source ~/ct3d/jobs/env.sh
if [ "$1" = "--setup" ]; then
  python -c "from nnInteractive.model_management import ensure_model_available as e; print(e('nnInteractive_v1.0'))"
  du -sh ~/.nninteractive 2>/dev/null; exit 0
fi
echo "start $(date), GPU $CUDA_VISIBLE_DEVICES"
python ~/ct3d/jobs/loop_finder.py "$@"
echo "done $(date)"
