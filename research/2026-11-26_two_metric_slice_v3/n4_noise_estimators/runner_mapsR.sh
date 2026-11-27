#!/bin/bash
# Route N4 map queue R (S2 at d_{8,4}, delay window): two lanes, one process each (budget 2), pinned by the caller's taskset shell.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/n4_noise_estimators
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/n4
mkdir -p logs
lane() {
  for job in "$@"; do
    set -- $job
    date -u +"%FT%TZ start $job" >> logs/queue.log
    $PY -B n4_maps.py basis $1 $2 $3 $4 delays_r.json $S/mapsR_e$1_eta$2_K$3.npz >> logs/mapsR.log 2>> logs/mapsR.err
    date -u +"%FT%TZ end $job rc=$?" >> logs/queue.log
  done
}
lane "0 0 64 192" "0 0 128 320" "1e-4 3e-6 64 192" &
L1=$!
lane "1e-4 0 64 192" "1e-4 0 128 320" "1e-4 3e-6 128 320" &
L2=$!
echo "lanes $L1 $L2" >> logs/queue.log
wait $L1 $L2
date -u +"%FT%TZ all maps done" >> logs/queue.log
