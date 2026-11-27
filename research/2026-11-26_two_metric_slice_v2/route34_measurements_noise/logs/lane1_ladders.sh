#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
for s in 0 1; do
  /usr/bin/time -v $PY -B config_ladder.py plus_d16_rtol12 $s 2048 config_ladder_d16_s$s.json 2> logs/config_ladder_d16_s$s.stderr
done
/usr/bin/time -v $PY -B config_ladder.py plus_d48_rtol12 0 1024 config_ladder_d48_s0.json 2> logs/config_ladder_d48_s0.stderr
