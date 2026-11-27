#!/bin/bash
# Launched after the primary ladder: analysis (CPUs 4,5) and high-frequency probes (CPUs 6-9).
SUB=/mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp3_inhomogeneous
cd $SUB
nohup setsid ./pyrun.sh 4 ladder_plus_d16_rtol12_s0.json ladder_analyze.py plus_d16_rtol12 0 > /dev/null 2>&1 < /dev/null &
nohup setsid ./pyrun.sh 5 ladder_plus_d16_rtol12_s1.json ladder_analyze.py plus_d16_rtol12 1 > /dev/null 2>&1 < /dev/null &
nohup setsid ./pyrun.sh 6-9 probes_d16_rtol12.json probes.py probes_d16_rtol12 1e-12 4 16 0.12 24 216,349,565,914,1479,2393,3872,6265,10137,16402,26539,42941,300,1000,3000,9000 > /dev/null 2>&1 < /dev/null &
