#!/bin/bash
tail --pid=465619 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_scan.py zero 0.003 128 512 wave4/zero_e0.003_K128.json > logs/w4_zero_e0.003_K128.out 2> logs/w4_zero_e0.003_K128.stderr
W4_METHOD=GBS /usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_scan.py zero 0.01 32 128 wave4/zero_e0.01_K32_gbs.json > logs/w4_zero_e0.01_K32_gbs.out 2> logs/w4_zero_e0.01_K32_gbs.stderr
W4_METHOD=GBS /usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_scan.py zero 0.1 32 128 wave4/zero_e0.1_K32_gbs.json > logs/w4_zero_e0.1_K32_gbs.out 2> logs/w4_zero_e0.1_K32_gbs.stderr
