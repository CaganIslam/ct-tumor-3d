#!/bin/bash
# Run the pipeline over a dataset, restarting the worker every few cases so that GPU memory is freed.
# Usage: bash scripts/run_pipeline.sh data/adrenal_acc/nifti out/adrenal_acc
# TOTALSEG=/path/to/TotalSegmentator picks another installation of TotalSegmentator.
cd "$(dirname "$0")/.."
DATA=$1; OUT=$2; shift 2
mkdir -p "$OUT"
LOG=$OUT/run.log
fails=0
while true; do
  .venv/bin/python src/run_pipeline.py --data "$DATA" --out "$OUT" --max-cases 3 "$@" >> "$LOG" 2>&1
  rc=$?
  [ $rc -eq 3 ] && break
  if [ $rc -ne 0 ]; then fails=$((fails + 1)); echo "worker exit $rc (fail $fails) $(date)" >> "$LOG"; [ $fails -ge 5 ] && break; sleep 10; else fails=0; fi
done
echo "ALL DONE $(date)" >> "$LOG"
