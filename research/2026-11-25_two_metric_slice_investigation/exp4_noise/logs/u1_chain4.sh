#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while pgrep -f "logs/u1_chain3.sh" > /dev/null; do sleep 5; done
taskset -c 1,10,11 python -B u1_noise.py dprime u1_dprime.jsonl 3 > logs/u1_dprime.log 2>&1
