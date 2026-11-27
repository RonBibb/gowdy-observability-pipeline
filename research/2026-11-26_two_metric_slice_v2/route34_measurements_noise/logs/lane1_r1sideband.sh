#!/bin/bash
tail --pid=397817 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
for E in 1e-4 3e-4; do
  /usr/bin/time -v $PY -B sideband_check.py sideband_r1_eps${E}_f64.json eps=$E w=1 v=0.5 K_in=12 n=64 d=0.7853981633974483 prec=f64 a=2 Ph=0.2 Jmax=12 refine=1 > logs/sideband_r1_${E}_f64.out 2> logs/sideband_r1_${E}_f64.stderr
done
