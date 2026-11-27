#!/bin/bash
tail --pid=397822 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
/usr/bin/time -v $PY -B sideband_check.py sideband_r1_eps3e-4_ld.json eps=3e-4 w=1 v=0.5 K_in=10 n=64 d=0.7853981633974483 prec=ld a=2 Ph=0.2 Jmax=8 refine=0 > logs/sideband_r1_3e-4_ld.out 2> logs/sideband_r1_3e-4_ld.stderr
