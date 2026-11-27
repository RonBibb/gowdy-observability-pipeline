#!/bin/bash
tail --pid=465616 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
for E in 0.01 0.03; do /usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_scan.py zero $E 128 512 wave4/zero_e${E}_K128.json > logs/w4_zero_e${E}_K128.out 2> logs/w4_zero_e${E}_K128.stderr; done
