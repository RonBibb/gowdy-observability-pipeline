#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B stalled_replay.py stalled_replay.json /mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34 > logs/stalled_replay.out 2> logs/stalled_replay.stderr
