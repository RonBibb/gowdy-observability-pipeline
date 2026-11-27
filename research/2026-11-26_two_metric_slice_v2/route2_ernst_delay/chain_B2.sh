#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd "$(dirname "$0")"
echo "$(date -u +%H:%M:%S) start box flat (rerun after argument fix)" >> box.log
$PY -B cert_delay.py box flat 0.02 0.25 0.02 0.20 9 > box_flat_d002-025_eps002-020.json 2> box_flat_d002-025_eps002-020.stderr
echo "$(date -u +%H:%M:%S) done box flat" >> box.log
echo "$(date -u +%H:%M:%S) start box gauge" >> box.log
$PY -B cert_delay.py box gauge 0.002 0.27 0.10 0.14 4 > box_gauge_d0002-027_eps010-014.json 2> box_gauge_d0002-027_eps010-014.stderr
echo "$(date -u +%H:%M:%S) done box gauge" >> box.log
