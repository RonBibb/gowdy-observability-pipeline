#!/bin/bash
# Route S queue F (one process at a time): the S-c channel test, sector E at K = 2048, then sector O at K = 1024, 2048.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
PY=/home/parallels/codex-p344-audit-venv/bin/python
date -u +"%FT%TZ start s_cfloor 3e-4 K2048 E" >> logs/queue.log
$PY -B s_cfloor.py evidence/cfloor_e3e-4_K2048_E.json 3e-4 2048 E > logs/cfloor_e3e-4_K2048_E.out 2> logs/cfloor_e3e-4_K2048_E.err
date -u +"%FT%TZ start s_cfloor 3e-4 K1024 O" >> logs/queue.log
$PY -B s_cfloor.py evidence/cfloor_e3e-4_K1024_O.json 3e-4 1024 O > logs/cfloor_e3e-4_K1024_O.out 2> logs/cfloor_e3e-4_K1024_O.err
date -u +"%FT%TZ start s_cfloor 3e-4 K2048 O" >> logs/queue.log
$PY -B s_cfloor.py evidence/cfloor_e3e-4_K2048_O.json 3e-4 2048 O > logs/cfloor_e3e-4_K2048_O.out 2> logs/cfloor_e3e-4_K2048_O.err
date -u +"%FT%TZ end queue F" >> logs/queue.log
