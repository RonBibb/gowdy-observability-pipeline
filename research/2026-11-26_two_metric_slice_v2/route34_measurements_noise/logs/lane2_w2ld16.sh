#!/bin/bash
tail --pid=429826 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B halfpi_ld.py wave2/halfpi_ld_K16.json 16 64 1.5707963267948966 > logs/w2_halfpi_ld16.out 2> logs/w2_halfpi_ld16.stderr
