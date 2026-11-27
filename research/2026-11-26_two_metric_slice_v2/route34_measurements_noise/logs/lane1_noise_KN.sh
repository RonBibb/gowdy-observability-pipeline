#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
for P in K N; do
  /usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B noise_study.py $P noise_$P.jsonl noise_${P}_summary.json > logs/noise_$P.out 2> logs/noise_$P.stderr
done
