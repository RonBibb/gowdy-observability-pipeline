#!/bin/bash
# Route T1 queue 4 (one process at a time): waits for queue 3, then the F_0 replacement check and the CSV tables.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1
P3=$(cat logs/run_q3.pid)
timeout 2400 tail --pid=$P3 -f /dev/null
date -u +"%FT%TZ start q4 f0 check + tables" >> logs/queue.log
$PY -B t1_f0_check.py f0_check.json $S/maps_e3e-4_K128.npz $S/maps_e3e-3_K128.npz $S/maps_e1e-2_K128.npz \
    $S/maps_e3e-3_K256.npz > logs/f0_check.out 2> logs/f0_check.err
$PY -B t1_tables.py constants.csv collapse_pi2.csv analysis_K64.json analysis_K128.json analysis_K256.json \
    > logs/tables.out 2> logs/tables.err
sha256sum $S/*.npz > logs/scratch_npz_sha256.txt
date -u +"%FT%TZ end q4" >> logs/queue.log
