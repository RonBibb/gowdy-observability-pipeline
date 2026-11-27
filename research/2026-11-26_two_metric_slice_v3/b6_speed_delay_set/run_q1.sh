#!/bin/bash
# Queue 1 (B6): full linearization F_eps at the 34 delays of delays_main.json, K = 64, N = 192, one worker per call.
# usage (inside the pinned shell): ./run_q1.sh LOG EPS1 [EPS2 ...]
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/b6
LOG=$1; shift
for e in "$@"; do
  echo "$(date -u +%H:%M:%SZ) start eps=$e worker $$ $(grep Cpus_allowed_list /proc/$$/status | tr -s '\t' ' ')" >> "$LOG"
  $PY -B b6_maps.py "$e" 64 192 delays_main.json "$S/maps_e${e}_K64.npz" >> "$LOG" 2>&1
  echo "$(date -u +%H:%M:%SZ) end eps=$e rc=$?" >> "$LOG"
done
