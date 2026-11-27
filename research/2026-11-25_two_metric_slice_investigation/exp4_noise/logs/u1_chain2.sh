#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while pgrep -f u1_chain.sh > /dev/null; do sleep 5; done
taskset -c 1,10,11 python -B u1_probe.py probe_ext u1_probe_ext.jsonl 3 > logs/u1_probe_ext.log 2>&1
taskset -c 1,10,11 python -B u1_probe.py probe_K32 u1_probe_K32.jsonl 3 > logs/u1_probe_K32.log 2>&1
taskset -c 1 python -B u1_noise.py ladder u1_ladder.json > logs/u1_ladder.log 2>&1
