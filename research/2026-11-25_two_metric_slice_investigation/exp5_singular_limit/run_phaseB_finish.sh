#!/bin/bash
# Remaining Phase B steps under the new core policy: no taskset, at most 2 concurrent processes, 1 thread each.
. /home/parallels/codex-p344-audit-venv/bin/activate
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp5_singular_limit
R="env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B"
( /usr/bin/time -f "limits d2 wall %e s" $R phaseB.py limits d2 4096 256,2048,4096 > phaseB_limits_d2.json 2> phaseB_limits_d2.err ) &
P2=$!
while kill -0 326928 2>/dev/null; do sleep 5; done
/usr/bin/time -f "limits d3 wall %e s" $R phaseB.py limits d3 2048 64,512,2048 > phaseB_limits_d3.json 2> phaseB_limits_d3.err
wait $P2
$R phaseB_summary.py > phaseB_summary.json 2> phaseB_summary.err
echo finished
