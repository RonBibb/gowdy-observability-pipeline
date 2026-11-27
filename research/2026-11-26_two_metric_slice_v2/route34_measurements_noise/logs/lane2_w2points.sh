#!/bin/bash
tail --pid=422386 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
/usr/bin/time -v $PY -B delay_points.py resonances wave2/resonances.json > logs/w2_resonances.out 2> logs/w2_resonances.stderr
/usr/bin/time -v $PY -B delay_points.py probes wave2/probes.json > logs/w2_probes.out 2> logs/w2_probes.stderr
