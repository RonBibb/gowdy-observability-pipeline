#!/bin/bash
# Route S queue G (one process at a time): Delta_O maximizer at 1e-4, then the full map on both Delta_O maximizers
# (split at |k| <= 512, both parts at 1e6 x amplitude).
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/s
date -u +"%FT%TZ start s_band_delta 1e-4 with vector" >> logs/queue.log
$PY -B s_band_delta.py evidence/band_delta_e1e-4_v.json 1e-4 2048 $S/vec_dmax_K2048_e1e-4.npz > logs/band_delta_v_e1e-4.out 2> logs/band_delta_v_e1e-4.err
for E in 3e-4 1e-4; do
  date -u +"%FT%TZ start apply_split dmax eps=$E" >> logs/queue.log
  S_SPLIT_SCALE=1e6 $PY -B s_packets.py apply_split $S/vec_dmax_K2048_e$E.npz dmax evidence/full_dmax_split512_scale1e6_K2048_e$E.json 512 > logs/apply_dmax_e$E.out 2> logs/apply_dmax_e$E.err
done
date -u +"%FT%TZ end queue G" >> logs/queue.log
