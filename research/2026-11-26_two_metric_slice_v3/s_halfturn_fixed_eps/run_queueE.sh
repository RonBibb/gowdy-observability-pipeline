#!/bin/bash
# Route S queue E (one process at a time): waits for queue D, then the eps -> 0 control (full maps at eps = 1e-6, 1e-8,
# K = 16) and the Delta_O band at eps = 1e-4.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/s
timeout 3000 tail --pid=$(cat logs/run_queueD.pid) -f /dev/null
for E in 1e-6 1e-8; do
  date -u +"%FT%TZ start t1_maps eps=$E K16" >> logs/queue.log
  $PY -B ../t1_asymptotic_targets/t1_maps.py $E 16 64 $S/maps_e${E}_K16_S.npz > logs/maps_e${E}.out 2> logs/maps_e${E}.err
done
date -u +"%FT%TZ start s_delta eps->0 control" >> logs/queue.log
$PY -B s_delta.py evidence/delta_eps0_limit.json $S/maps_e1e-6_K16_S.npz $S/maps_e1e-8_K16_S.npz > logs/s_delta_eps0.out 2> logs/s_delta_eps0.err
date -u +"%FT%TZ start s_band_delta 1e-4" >> logs/queue.log
$PY -B s_band_delta.py evidence/band_delta_e1e-4.json 1e-4 2048 > logs/band_delta_e1e-4.out 2> logs/band_delta_e1e-4.err
date -u +"%FT%TZ end queue E" >> logs/queue.log
