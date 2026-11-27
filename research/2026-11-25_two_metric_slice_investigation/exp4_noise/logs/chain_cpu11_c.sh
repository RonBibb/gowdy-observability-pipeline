#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while kill -0 295101 2>/dev/null; do sleep 5; done
taskset -c 11 python -B e3_nonlinear.py eps_scan /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise/e3_eps_scan.jsonl 1 > logs/e3_eps_scan.log 2>&1
taskset -c 11 python -B e3_nonlinear.py refine /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise/e3_refine.jsonl 1 > logs/e3_refine.log 2>&1
