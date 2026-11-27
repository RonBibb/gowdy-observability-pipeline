#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
for P in sigma KN; do
  /usr/bin/time -v $PY -B noise_route1.py 3e-4 $P noise_r1_3e-4_$P.jsonl noise_r1_3e-4_${P}_summary.json > logs/noise_r1_3e-4_$P.out 2> logs/noise_r1_3e-4_$P.stderr
done
