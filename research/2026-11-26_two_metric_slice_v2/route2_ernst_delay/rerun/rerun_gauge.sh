#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route2_ernst_delay
while kill -0 394063 2>/dev/null; do timeout 5 tail -f /dev/null; done
echo "$(date -u +%H:%M:%S) start sweep gauge" >> rerun/rerun.log
$PY -B cert_delay.py sweep gauge 0.12 0.12 > rerun/sweep_gauge_eps012.json 2> rerun/sweep_gauge_eps012.stderr
echo "$(date -u +%H:%M:%S) done sweep gauge" >> rerun/rerun.log
