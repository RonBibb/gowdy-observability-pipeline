#!/bin/bash
# Reproducibility reruns of the decisive certificates with the final code (one process per slot).
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route2_ernst_delay
echo "$(date -u +%H:%M:%S) start controls" >> rerun/rerun.log
$PY -B cert_delay.py controls > rerun/controls.json 2> rerun/controls.stderr
echo "$(date -u +%H:%M:%S) start sweep flat" >> rerun/rerun.log
$PY -B cert_delay.py sweep flat 0.12 0.12 > rerun/sweep_flat_eps012.json 2> rerun/sweep_flat_eps012.stderr
echo "$(date -u +%H:%M:%S) done sweep flat" >> rerun/rerun.log
