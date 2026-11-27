#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 10 python -B v4_generic.py v4_generic.json 160 200 1024 > logs/v4.log 2>&1
taskset -c 10 python -B e3_nonlinear.py resonance_lite /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise/e3_resonance_lite.jsonl 1 > logs/e3_resonance_lite.log 2>&1
