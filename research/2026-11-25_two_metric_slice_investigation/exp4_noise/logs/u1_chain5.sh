#!/bin/bash
# New core policy (coordinator, 23:40Z): no taskset pinning; at most 4 concurrent compute processes.
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B u1_probe.py probe_ext u1_probe_ext.jsonl 4 >> logs/u1_probe_ext.log 2>&1
python -B u1_probe.py probe_K32 u1_probe_K32.jsonl 4 > logs/u1_probe_K32.log 2>&1
python -B u1_noise.py ladder u1_ladder_K128.json 32 64 128 > logs/u1_ladder_K128.log 2>&1 &
python -B u1_noise.py ladder u1_ladder_K256.json 256 > logs/u1_ladder_K256.log 2>&1 &
python -B u1_noise.py ladder u1_ladder_K384.json 384 > logs/u1_ladder_K384.log 2>&1 &
python -B u1_noise.py dprime u1_dprime_K64.jsonl 1 > logs/u1_dprime_K64.log 2>&1 &
wait
python -B u1_noise.py dprime u1_dprime.jsonl 4 > logs/u1_dprime.log 2>&1
