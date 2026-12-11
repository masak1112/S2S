#!/bin/bash
# Submit 12 jobs, one per month of 2019, 15 members each.
cd "$(dirname "$0")" || exit 1
for m in $(seq 1 12); do
  sbatch --job-name=tc1to20_m$(printf %02d $m) dsi_a100_2gpu_infer_v2_timecond1to20.sh $m
done
