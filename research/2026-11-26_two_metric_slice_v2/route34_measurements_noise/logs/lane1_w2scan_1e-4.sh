#!/bin/bash
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route34_measurements_noise
PY=/home/parallels/codex-p344-audit-venv/bin/python
for KN in "16 64" "32 128" "64 256"; do
  set -- $KN
  /usr/bin/time -v $PY -B delay_scan.py 1e-4 $1 $2 DOP853 wave2/scan_e1e-4_K$1_dop > logs/w2_scan_e1e-4_K$1_dop.out 2> logs/w2_scan_e1e-4_K$1_dop.stderr
done
/usr/bin/time -v $PY -B delay_scan.py 1e-4 32 128 GBS wave2/scan_e1e-4_K32_gbs 0.005 > logs/w2_scan_e1e-4_K32_gbs.out 2> logs/w2_scan_e1e-4_K32_gbs.stderr
