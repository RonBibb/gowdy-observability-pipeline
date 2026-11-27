#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B noise_study.py tik noise_tik.jsonl noise_tik_summary.json > logs/noise_tik.out 2> logs/noise_tik.stderr
