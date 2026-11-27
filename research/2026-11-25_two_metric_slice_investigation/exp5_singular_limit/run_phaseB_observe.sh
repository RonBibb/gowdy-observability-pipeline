#!/bin/bash
# Phase B observation sweeps on CPU 3 (one process at a time)
. /home/parallels/codex-p344-audit-venv/bin/activate
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp5_singular_limit
for spec in 'd1 d1 4096' 'd2 d2 4096' 'd3 node32 2048'; do
  set -- $spec
  /usr/bin/time -f "$1 wall %e s" taskset -c 3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B phaseB.py observe $1 $2 $3 > phaseB_observe_$1.json 2> phaseB_observe_$1.err
done
