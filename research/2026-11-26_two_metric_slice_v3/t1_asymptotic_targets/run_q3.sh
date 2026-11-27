#!/bin/bash
# Route T1 queue 3 (one process at a time): waits for queue 2, then controls, analyses, 6B directions, K = 256 at 3e-3.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1
R6B=/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route6b_pi2_floor
P2=$(cat logs/run_k128.pid)
timeout 1500 tail --pid=$P2 -f /dev/null
date -u +"%FT%TZ start q3 eps0+analyses" >> logs/queue.log
$PY -B t1_eps0_exact.py eps0_exact.json $S/maps_e0_K64.npz > logs/eps0_exact.out 2> logs/eps0_exact.err
$PY -B t1_analyze.py analysis_K64.json $S/maps_e0_K64.npz $S/maps_e1e-4_K64.npz $S/maps_e3e-4_K64.npz \
    $S/maps_e1e-3_K64.npz $S/maps_e3e-3_K64.npz $S/maps_e1e-2_K64.npz $S/maps_e3e-2_K64.npz \
    > logs/analysis_K64.out 2> logs/analysis_K64.err
$PY -B t1_analyze.py analysis_K128.json $S/maps_e1e-4_K128.npz $S/maps_e3e-4_K128.npz $S/maps_e3e-3_K128.npz \
    $S/maps_e1e-2_K128.npz $S/maps_e3e-2_K128.npz > logs/analysis_K128.out 2> logs/analysis_K128.err
date -u +"%FT%TZ start q3 6B directions" >> logs/queue.log
cp $R6B/an_K512_dirs.json $S/r6b_an_K512_dirs_copy.json
sha256sum $R6B/an_K512_dirs.json > logs/r6b_dirs_sha256.txt
$PY -B t1_apply_direction.py $S/r6b_an_K512_dirs_copy.json dirs_6B_an_K512.json > logs/dirs_6B.out 2> logs/dirs_6B.err
date -u +"%FT%TZ start eps=3e-3 K=256" >> logs/queue.log
$PY -B t1_maps.py 3e-3 256 576 $S/maps_e3e-3_K256.npz >> logs/maps_K256.log 2>> logs/maps_K256.err
date -u +"%FT%TZ end eps=3e-3 K=256" >> logs/queue.log
$PY -B t1_analyze.py analysis_K256.json $S/maps_e3e-3_K256.npz > logs/analysis_K256.out 2> logs/analysis_K256.err
date -u +"%FT%TZ end q3" >> logs/queue.log
