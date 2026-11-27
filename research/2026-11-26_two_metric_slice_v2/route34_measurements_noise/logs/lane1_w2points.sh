#!/bin/bash
tail --pid=422381 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
/usr/bin/time -v $PY -B delay_points.py halfpi wave2/halfpi.json > logs/w2_halfpi.out 2> logs/w2_halfpi.stderr
