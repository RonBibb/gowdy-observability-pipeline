#!/bin/bash
# Route S queue D (one process at a time): waits for queue A, then the S-a bound, a fresh T1-format map, the Delta bands,
# and 6B's K = 1024 directions through the full linearization (sector O test; sector E as a control on T1's values).
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/s
T1S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1
V2=/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2
timeout 3000 tail --pid=$(cat logs/run_modes.pid) -f /dev/null
date -u +"%FT%TZ start s_bound" >> logs/queue.log
$PY -B s_bound.py evidence/s_a_bound.json 400 1e-3 3e-4 1e-4 > logs/s_bound.out 2> logs/s_bound.err
date -u +"%FT%TZ start fresh t1_maps e1e-4 K64" >> logs/queue.log
$PY -B ../t1_asymptotic_targets/t1_maps.py 1e-4 64 192 $S/maps_e1e-4_K64_S.npz > logs/maps_S.out 2> logs/maps_S.err
date -u +"%FT%TZ start s_delta" >> logs/queue.log
$PY -B s_delta.py evidence/delta_bands.json $S/maps_e1e-4_K64_S.npz $T1S/maps_e1e-4_K128.npz $T1S/maps_e3e-4_K128.npz \
    $T1S/maps_e1e-3_K64.npz $T1S/maps_e3e-3_K128.npz $T1S/maps_e1e-2_K128.npz > logs/s_delta.out 2> logs/s_delta.err
for cs in "9 O" "10 O" "9 E" "10 E"; do
  set -- $cs
  date -u +"%FT%TZ start apply6b case $1 sector $2" >> logs/queue.log
  $PY -B s_packets.py apply6b $V2/route6b_pi2_floor/weakest_directions.json $1 $2 evidence/full_6B_case$1_$2.json \
      > logs/apply6b_$1_$2.out 2> logs/apply6b_$1_$2.err
done
date -u +"%FT%TZ end queue D" >> logs/queue.log
