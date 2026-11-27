#!/bin/bash
# Route T1 queue 2 (one process at a time): controls, K = 64 analysis, then K = 128 maps.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1
date -u +"%FT%TZ start controls+analysis K64" >> logs/queue.log
$PY -B t1_tail_check.py > tail_check.json 2> logs/tail_check.err
$PY -B t1_eps0_exact.py eps0_exact.json $S/maps_e0_K64.npz > logs/eps0_exact.out 2> logs/eps0_exact.err
$PY -B t1_analyze.py analysis_K64.json $S/maps_e0_K64.npz $S/maps_e1e-4_K64.npz $S/maps_e3e-4_K64.npz \
    $S/maps_e1e-3_K64.npz $S/maps_e3e-3_K64.npz $S/maps_e1e-2_K64.npz $S/maps_e3e-2_K64.npz \
    > logs/analysis_K64.out 2> logs/analysis_K64.err
date -u +"%FT%TZ end controls+analysis K64" >> logs/queue.log
for e in 3e-4 1e-2 1e-4 3e-2 3e-3; do
  date -u +"%FT%TZ start eps=$e K=128" >> logs/queue.log
  $PY -B t1_maps.py $e 128 320 $S/maps_e${e}_K128.npz >> logs/maps_K128.log 2>> logs/maps_K128.err
  date -u +"%FT%TZ end eps=$e K=128" >> logs/queue.log
done
