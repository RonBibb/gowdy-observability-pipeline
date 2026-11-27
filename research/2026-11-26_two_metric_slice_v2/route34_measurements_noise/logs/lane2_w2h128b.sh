#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
HALFPI128_ONLY=128:0.0003 /usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B delay_points.py halfpi128 wave2/halfpi128.json > logs/w2_halfpi128b.out 2> logs/w2_halfpi128b.stderr
