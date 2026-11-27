#!/bin/bash
# Phase B gains (d2, d3) and limit responses (d1, d2, d3) on CPU 3, one process at a time
. /home/parallels/codex-p344-audit-venv/bin/activate
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp5_singular_limit
R='taskset -c 3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B'
/usr/bin/time -f 'gains d2 wall %e s' $R phaseB.py gains d2 4096 > phaseB_gains_d2.json 2> phaseB_gains_d2.err
/usr/bin/time -f 'gains d3 wall %e s' $R phaseB.py gains d3 2048 > phaseB_gains_d3.json 2> phaseB_gains_d3.err
/usr/bin/time -f 'limits d1 wall %e s' $R phaseB.py limits d1 4096 256,2048,4096 > phaseB_limits_d1.json 2> phaseB_limits_d1.err
/usr/bin/time -f 'limits d2 wall %e s' $R phaseB.py limits d2 4096 256,2048,4096 > phaseB_limits_d2.json 2> phaseB_limits_d2.err
/usr/bin/time -f 'limits d3 wall %e s' $R phaseB.py limits d3 2048 64,512,2048 > phaseB_limits_d3.json 2> phaseB_limits_d3.err
$R phaseB_summary.py > phaseB_summary.json 2> phaseB_summary.err
