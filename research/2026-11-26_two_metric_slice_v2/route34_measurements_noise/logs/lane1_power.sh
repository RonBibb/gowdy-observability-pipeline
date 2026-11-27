#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34
/usr/bin/time -v $PY -B radius_power.py 16 256 A 200 radius_power_K16_A.json - $S/dirA_K16.npz > logs/radius_power_K16_A.out 2> logs/radius_power_K16_A.stderr
/usr/bin/time -v $PY -B radius_power.py 32 256 A 60 radius_power_K32_A.json $S/dirA_K16.npz $S/dirA_K32.npz > logs/radius_power_K32_A.out 2> logs/radius_power_K32_A.stderr
/usr/bin/time -v $PY -B radius_power.py 64 256 A 40 radius_power_K64_A.json $S/dirA_K32.npz $S/dirA_K64.npz > logs/radius_power_K64_A.out 2> logs/radius_power_K64_A.stderr
