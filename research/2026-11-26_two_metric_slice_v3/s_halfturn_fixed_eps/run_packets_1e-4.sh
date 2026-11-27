#!/bin/bash
# Route S queue for eps = 1e-4: build the K = 2048 sector-E vectors, then the full linearization on each (one process).
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/s
date -u +"%FT%TZ start build eps=1e-4" >> logs/queue.log
$PY -B s_packets.py build 1e-4 $S/vec_K2048_e1e-4.npz > logs/build_e1e-4.out 2> logs/build_e1e-4.err
date -u +"%FT%TZ start apply packet eps=1e-4" >> logs/queue.log
$PY -B s_packets.py apply $S/vec_K2048_e1e-4.npz packet evidence/full_packet_K2048_e1e-4.json > logs/apply_packet_e1e-4.out 2> logs/apply_packet_e1e-4.err
date -u +"%FT%TZ start apply maximizer eps=1e-4" >> logs/queue.log
$PY -B s_packets.py apply $S/vec_K2048_e1e-4.npz max evidence/full_max_K2048_e1e-4.json > logs/apply_max_e1e-4.out 2> logs/apply_max_e1e-4.err
date -u +"%FT%TZ end packets eps=1e-4" >> logs/queue.log
