#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp3_inhomogeneous
. /home/parallels/codex-p344-audit-venv/bin/activate
cpu=$1; shift
for spec in "$@"; do
  r=${spec%%:*}; M=${spec##*:}
  /usr/bin/time -f "%e s wall" taskset -c $cpu env OPENBLAS_NUM_THREADS=1 python -B ld_integrator.py $r 64 $M 10 > /mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous/ld_c${r}_k64_M${M}_L10.json 2>> /mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous/ld_c${r}_k64_M${M}_L10.stderr
done
