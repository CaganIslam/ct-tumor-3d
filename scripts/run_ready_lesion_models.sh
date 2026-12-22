#!/bin/sh
# Run the lesion tasks of TotalSegmentator on CT volumes: the ready-model baseline
# for the region finder.
#
# Usage: scripts/run_ready_lesion_models.sh <out_dir> <ct.nii.gz> [<ct.nii.gz> ...]
# Output: <out_dir>/<case>/<task>/<class>.nii.gz and <out_dir>/timing.tsv
# Environment: TOTALSEG (path of the TotalSegmentator command, default: on PATH),
#              DEVICE (gpu, cpu or mps; default: mps).
set -e
OUT=$1; shift
TOTALSEG=${TOTALSEG:-TotalSegmentator}
DEVICE=${DEVICE:-mps}
TASKS="liver_lesions lung_nodules kidney_cysts"
mkdir -p "$OUT"
[ -f "$OUT/timing.tsv" ] || printf 'case\ttask\tseconds\n' > "$OUT/timing.tsv"
for ct in "$@"; do
  case_id=$(basename "$ct" .nii.gz)
  for task in $TASKS; do
    start=$(date +%s)
    "$TOTALSEG" -i "$ct" -o "$OUT/$case_id/$task" -ta "$task" -d "$DEVICE"
    end=$(date +%s)
    printf '%s\t%s\t%s\n' "$case_id" "$task" "$((end - start))" >> "$OUT/timing.tsv"
  done
done
