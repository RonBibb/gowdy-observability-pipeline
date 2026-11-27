#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while pgrep -f chain_cpu11_c.sh > /dev/null; do sleep 5; done
taskset -c 11 python -B e3_nonlinear.py K2047_refine /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise/e3_K2047_refine.jsonl 1 > logs/e3_K2047_refine.log 2>&1
