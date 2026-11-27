#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
/usr/bin/time -v $PY -B sideband_check.py sideband_w4_eps0.05_f64.json eps=0.05 w=4 v=0.36 K_in=16 n=128 d=0.19634954084936207 prec=f64 > logs/sideband_w4.out 2> logs/sideband_w4.stderr
/usr/bin/time -v $PY -B multistart.py multistart.jsonl > logs/multistart.out 2> logs/multistart.stderr
