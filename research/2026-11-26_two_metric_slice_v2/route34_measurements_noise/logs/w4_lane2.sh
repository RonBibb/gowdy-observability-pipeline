#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
for E in 0.01 0.003; do for KN in '16 64' '32 128' '64 256'; do set -- $KN; /usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_scan.py floor $E $1 $2 wave4/floor_e${E}_K$1.json > logs/w4_floor_e${E}_K$1.out 2> logs/w4_floor_e${E}_K$1.stderr; done; done
