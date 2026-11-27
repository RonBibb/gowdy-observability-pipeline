#!/bin/bash
# Route S queue A: per-mode remainder evidence for S-a (one process at a time).
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
PY=/home/parallels/codex-p344-audit-venv/bin/python
date -u +"%FT%TZ start modes full grid J=16" >> logs/queue.log
$PY -B s_modes.py evidence/modes_fullgrid_J16.json 16 64 0 1e-3,2e-3,4e-3 > logs/modes_fullgrid.out 2> logs/modes_fullgrid.err
date -u +"%FT%TZ start modes carriers" >> logs/queue.log
$PY -B s_modes.py evidence/modes_carriers.json 4 16 32,64,128,256,512,1024,2048,4096 1e-3,2e-3,4e-3 > logs/modes_carriers.out 2> logs/modes_carriers.err
date -u +"%FT%TZ end modes" >> logs/queue.log
