#!/bin/bash
# no taskset (policy 23:40Z); runs after chain5's probe_ext finishes, as a 5th process only while chain5 has <= 3 running
cd /mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp4_noise
. /home/parallels/codex-p344-audit-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while pgrep -f 'logs/u1_chain5.sh' > /dev/null; do sleep 5; done
python -B u1_localmin.py u1_localmin.json > logs/u1_localmin.log 2>&1
