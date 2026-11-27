#!/bin/bash
# Route T1 queue 6 (one process at a time): the speed estimate at d = pi/2, eps = 1e-4 (coordinator priority, 12:50Z).
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1
date -u +"%FT%TZ start q6 speed bands K128" >> logs/queue.log
$PY -B t1_speed_bands.py speed_bands_K128.json $S/maps_e1e-4_K128.npz $S/maps_e3e-4_K128.npz $S/maps_e3e-3_K128.npz \
    $S/maps_e1e-2_K128.npz > logs/speed_bands_K128.out 2> logs/speed_bands_K128.err
date -u +"%FT%TZ start q6 adversarial eps=1e-4" >> logs/queue.log
$PY -B t1_adversarial.py 1e-4 adversarial_e1e-4.json > logs/adversarial.out 2> logs/adversarial.err
date -u +"%FT%TZ start eps=1e-4 K=256 (t_eval fix)" >> logs/queue.log
$PY -B t1_maps.py 1e-4 256 576 $S/maps_e1e-4_K256.npz >> logs/maps_K256.log 2>> logs/maps_K256.err
date -u +"%FT%TZ end eps=1e-4 K=256" >> logs/queue.log
$PY -B t1_speed_bands.py speed_bands_K256.json $S/maps_e1e-4_K256.npz > logs/speed_bands_K256.out 2> logs/speed_bands_K256.err
$PY -B t1_analyze.py analysis_K256.json $S/maps_e1e-4_K256.npz > logs/analysis_K256.out 2> logs/analysis_K256.err
$PY -B t1_tables.py constants.csv collapse_pi2.csv analysis_K64.json analysis_K128.json analysis_K256.json \
    > logs/tables.out 2> logs/tables.err
sha256sum $S/*.npz > logs/scratch_npz_sha256.txt
date -u +"%FT%TZ end q6" >> logs/queue.log
