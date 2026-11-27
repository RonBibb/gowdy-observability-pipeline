#!/bin/bash
tail --pid=465627 -f /dev/null
tail --pid=465623 -f /dev/null
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
/usr/bin/time -v /home/parallels/codex-p344-audit-venv/bin/python -B w4_sequence.py wave4/sequence.json /mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34/w4_rows_e1e-4_K128.npz /mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34/w4_rows_e3e-4_K128.npz /mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34/w4_rows_e1e-4_K64.npz /mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route34/w4_rows_e3e-4_K64.npz > logs/w4_sequence.out 2> logs/w4_sequence.stderr
