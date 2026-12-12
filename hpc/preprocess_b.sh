#!/bin/bash
#SBATCH --job-name=ct3d-preprocess
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d_b
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=../logs/%x-%j.out
# Usage: sbatch preprocess.sh --datasets mswal msd_liver kits23 cancerverse
#        sbatch --job-name=pre-test preprocess.sh --datasets mswal --id 902 --name PreTest --limit 5 --keep-images
set -e
source ~/ct3d/jobs/env.sh
echo "start $(date)"
python ~/ct3d/jobs/preprocess_finder.py -np 10 "$@"
du -sh ~/ct3d/nnunet/preprocessed/* ~/ct3d/data/finder 2>/dev/null
echo "done $(date)"
