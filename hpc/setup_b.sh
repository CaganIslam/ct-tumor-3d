#!/bin/bash
#SBATCH --job-name=ct3d-setup-b
#SBATCH --container-image=nvcr.io\#nvidia/pytorch:24.05-py3
#SBATCH --container-name=ct3d_b
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=../logs/%x-%j.out
# Installs nnU-Net and TotalSegmentator into the named container "ct3d" (its root file system is
# writable and kept between jobs; if it is ever removed, this job rebuilds it in a few minutes).
# - The container pip config adds pypi.ngc.nvidia.com, which does not resolve here: plain PyPI only.
# - The container torch is a pre-release (2.4.0a0), so "torch>=2.1.2" only matches with --pre;
#   the constraints keep torch and the other bundled packages from being replaced.
# - /users is mounted noexec: compiled packages cannot be loaded from the home folder, so nothing
#   is installed there.
set -e
echo "start $(date)"
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
pip list --format=freeze 2>/dev/null | grep -i -E "^(torch|torchvision|scipy|pillow)==" > ~/ct3d/jobs/constraints.txt
echo "numpy<2" >> ~/ct3d/jobs/constraints.txt
cat ~/ct3d/jobs/constraints.txt
pip install --pre --upgrade --no-cache-dir -q --index-url https://pypi.org/simple \
    -c ~/ct3d/jobs/constraints.txt "nnunetv2>=2.5" "TotalSegmentator>=2.4"
python -c "import torch, nnunetv2, totalsegmentator; print('torch', torch.__version__, torch.cuda.is_available())"
pip show nnunetv2 TotalSegmentator numpy torch blosc2 2>/dev/null | grep -E "^(Name|Version)"
export TOTALSEG_HOME_DIR=~/ct3d/totalseg
totalseg_download_weights -t total_fast || echo "weights will download on first use"
du -sh ~/ct3d/totalseg
echo "done $(date)"
