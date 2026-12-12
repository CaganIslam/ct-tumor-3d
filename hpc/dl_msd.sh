#!/bin/bash
#SBATCH --job-name=ct3d-dl-msd
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=../logs/%x-%j.out
# Usage: sbatch dl_msd.sh Task03_Liver
# Streams the MSD archive into ~/ct3d/tmp without keeping the tar; the test images (no labels)
# and macOS resource files are not extracted.
set -euo pipefail
task=$1
mkdir -p ~/ct3d/tmp
cd ~/ct3d/tmp
echo "start $task $(date)"
curl -sfL --retry 5 "https://msd-for-monai.s3-us-west-2.amazonaws.com/${task}.tar" \
  | tar -x --exclude="*/imagesTs/*" --exclude="._*" --exclude="*/._*"
echo "done $task $(date)"
ls "$task"/imagesTr | wc -l
du -sh "$task"
