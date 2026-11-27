#!/bin/bash
# Route N4 analysis for one band K: truths -> independent truth integration (grid 2n) -> study. One process at a time.
set -u
K=$1
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/n4_noise_estimators
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/n4
mkdir -p logs out
N2=$(( K == 64 ? 384 : 640 ))
date -u +"%FT%TZ start analysis K=$K" >> logs/queue.log
$PY -B n4_analyze.py truths $K $S/truths_K$K.npz >> logs/analysis_K$K.log 2>> logs/analysis_K$K.err
$PY -B n4_maps.py truth 1e-4 0 $N2 delays_n4.json $S/truths_K$K.npz $S/truthmaps_K$K.npz >> logs/analysis_K$K.log 2>> logs/analysis_K$K.err
$PY -B n4_analyze.py study $K out/n4_K$K $S/truthmaps_K$K.npz >> logs/analysis_K$K.log 2>> logs/analysis_K$K.err
date -u +"%FT%TZ end analysis K=$K rc=$?" >> logs/queue.log
