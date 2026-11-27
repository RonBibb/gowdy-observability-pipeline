#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B delay_points.py p1zero wave2/p1zero.json > logs/w2_p1zero.out 2> logs/w2_p1zero.stderr
