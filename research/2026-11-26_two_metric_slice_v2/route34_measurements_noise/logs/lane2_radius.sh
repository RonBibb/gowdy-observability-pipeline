#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B local_radius.py 16 256 local_radius_K16_n256.json 1 > logs/local_radius_K16.out 2> logs/local_radius_K16.stderr
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B local_radius.py 32 256 local_radius_K32_n256.json 0 > logs/local_radius_K32.out 2> logs/local_radius_K32.stderr
