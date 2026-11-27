#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp3_inhomogeneous
./pyrun.sh 10,11 ladder_plus_d16_eps003_rtol12.json ladder_columns.py plus_d16_eps003_rtol12 1e-12 512 2 plus 16 0.03
./pyrun.sh 10,11 probes_d16_eps003_rtol12.json probes.py probes_d16_eps003_rtol12 1e-12 2 16 0.03 24 914,3872,16402,1000
./pyrun.sh 10 ladder_plus_d16_eps003_rtol12_s0.json ladder_analyze.py plus_d16_eps003_rtol12 0 8,16,32,64,128,256,512
