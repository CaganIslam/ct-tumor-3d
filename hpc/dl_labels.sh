#!/bin/bash
#SBATCH --job-name=ct3d-dl-labels
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=../logs/%x-%j.out
# Expert labels that are not next to the scans:
# - CancerVerse lesion masks (0.55 GB archive, JHU): only the cases in ~/ct3d/jobs/cancerverse_*_ids.txt
#   are extracted, the archive is not kept.
# - KiTS23 segmentations: shallow clone of the challenge repository (the scans come from Hugging Face).
set -euo pipefail
mkdir -p ~/ct3d/labels && cd ~/ct3d/labels
echo "start $(date)"
cat ~/ct3d/jobs/cancerverse_train_ids.txt ~/ct3d/jobs/cancerverse_test_ids.txt \
  | sed 's|^|CancerVerse/CancerVerse/|; s|$|/segmentations|' > cv_members.txt
curl -sfL --retry 5 http://www.cs.jhu.edu/~zongwei/dataset/CancerVerse_Label.tar.gz \
  | tar -xz --strip-components=1 -T cv_members.txt
echo "cancerverse cases: $(ls CancerVerse | wc -l)"
[ -d kits23 ] || git clone -q --depth 1 https://github.com/neheller/kits23.git kits23
echo "kits23 cases: $(ls -d kits23/dataset/case_* | wc -l)"
du -sh CancerVerse kits23
echo "done $(date)"
