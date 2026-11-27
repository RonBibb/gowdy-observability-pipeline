#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while pgrep -f chain_cpu10_b.sh > /dev/null; do sleep 5; done
taskset -c 10 python -B e3_nonlinear.py N_scan /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise/e3_N_scan.jsonl 1 > logs/e3_N_scan.log 2>&1
