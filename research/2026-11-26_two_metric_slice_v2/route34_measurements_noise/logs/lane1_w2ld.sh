#!/bin/bash
tail --pid=423090 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B halfpi_ld.py wave2/halfpi_ld.json 8 32 1.5707963267948966 0.7853981633974483 > logs/w2_halfpi_ld.out 2> logs/w2_halfpi_ld.stderr
