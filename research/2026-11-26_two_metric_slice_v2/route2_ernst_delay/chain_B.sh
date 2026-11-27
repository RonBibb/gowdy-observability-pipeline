#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route2_ernst_delay
while kill -0 369873 2>/dev/null; do timeout 5 tail -f /dev/null; done
echo "$(date -u +%H:%M:%S) start box flat" >> box.log
$PY -B cert_delay.py box flat 0.02 0.25 0.02 0.20 9 > box_flat_d002-025_eps002-020.json 2> box_flat_d002-025_eps002-020.stderr
echo "$(date -u +%H:%M:%S) done box flat" >> box.log
