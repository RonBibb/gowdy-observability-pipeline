#!/bin/bash
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 1,10,11 python -B u1_probe.py probe u1_probe.jsonl 3 > logs/u1_probe.log 2>&1
taskset -c 1,10,11 python -B u1_noise.py sigma_scan u1_sigma_scan.jsonl 3 > logs/u1_sigma_scan.log 2>&1
taskset -c 1,10,11 python -B u1_noise.py K_scan u1_K_scan.jsonl 3 > logs/u1_K_scan.log 2>&1
taskset -c 1,10,11 python -B u1_noise.py N_scan u1_N_scan.jsonl 3 > logs/u1_N_scan.log 2>&1
taskset -c 1,10,11 python -B u1_noise.py eps_scan u1_eps_scan.jsonl 3 > logs/u1_eps_scan.log 2>&1
