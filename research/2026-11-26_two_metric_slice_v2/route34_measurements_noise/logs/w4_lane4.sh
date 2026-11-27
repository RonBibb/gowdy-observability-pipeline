#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_scan.py local 3e-4 128 512 wave4/local_e3e-4_K128.json /mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34/w4_rows_e3e-4_K128.npz > logs/w4_local_e3e-4_K128.out 2> logs/w4_local_e3e-4_K128.stderr
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_scan.py local 3e-4 64 256 wave4/local_e3e-4_K64.json /mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34/w4_rows_e3e-4_K64.npz > logs/w4_local_e3e-4_K64.out 2> logs/w4_local_e3e-4_K64.stderr
