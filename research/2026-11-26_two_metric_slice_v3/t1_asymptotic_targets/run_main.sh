#!/bin/bash
# Route T1 production queue: one process at a time (budget 1), pinned by the caller's taskset shell.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1
mkdir -p logs
$PY -B t1_tail_check.py > tail_check.json 2> logs/tail_check.err
for e in 0 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2; do
  date -u +"%FT%TZ start eps=$e K=64" >> logs/queue.log
  $PY -B t1_maps.py $e 64 192 $S/maps_e${e}_K64.npz >> logs/maps_K64.log 2>> logs/maps_K64.err
  date -u +"%FT%TZ end eps=$e K=64" >> logs/queue.log
done
