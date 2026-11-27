#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B noise_study.py sigma noise_sigma.jsonl noise_sigma_summary.json > logs/noise_sigma.out 2> logs/noise_sigma.stderr
