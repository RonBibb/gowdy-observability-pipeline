#!/bin/bash
# Route S queue H (one process at a time): the pre-registered full-map test on the Delta_O maximizers, unscaled split at
# |k| <= 512 with the spectral cutoff m <= 528 on the low part; then the diagnostic control at 3e-4.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/s
for E in 3e-4 1e-4; do
  date -u +"%FT%TZ start apply_split dmax eps=$E split 512 cutoff 528" >> logs/queue.log
  S_CUT_MARGIN=16 $PY -B s_packets.py apply_split $S/vec_dmax_K2048_e$E.npz dmax evidence/full_dmax_split512_cut528_K2048_e$E.json 512 > logs/apply_dmax_cut_e$E.out 2> logs/apply_dmax_cut_e$E.err
done
date -u +"%FT%TZ end queue H" >> logs/queue.log
