#!/bin/bash
# Route T1 queue 5 (one process at a time): waits for queue 4, then applies the target map to route 6B's posted
# K = 1024 weakest directions (weakest_directions.json cases 9-11, sector E, which 6B reports as the weakest or
# degenerate to 1e-7 with O) and refreshes the tables and scratch hashes.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1
R6B=/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route6b_pi2_floor
P4=$(cat logs/run_q4.pid)
timeout 3000 tail --pid=$P4 -f /dev/null
date -u +"%FT%TZ start q5 6B K=1024 directions" >> logs/queue.log
cp $R6B/weakest_directions.json $S/r6b_weakest_directions_copy.json
sha256sum $R6B/weakest_directions.json >> logs/r6b_dirs_sha256.txt
T1_SECTORS=E $PY -B t1_apply_direction.py $S/r6b_weakest_directions_copy.json dirs_6B_K1024.json 9 10 11 \
    > logs/dirs_6B_K1024.out 2> logs/dirs_6B_K1024.err
sha256sum $S/*.npz > logs/scratch_npz_sha256.txt
date -u +"%FT%TZ end q5" >> logs/queue.log
