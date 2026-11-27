#!/bin/bash
# Queue 2 (B6): robustness of C_v at d_{2,1}, eps = 1e-4, on delays_robust.json (one worker per call).
# usage (inside the pinned shell): ./run_q2.sh LOG TAG EPS K N RTOL_READ [TAG EPS K N RTOL_READ ...]
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/b6
LOG=$1; shift
while [ $# -ge 5 ]; do
  tag=$1; e=$2; K=$3; N=$4; rr=$5; shift 5
  echo "$(date -u +%H:%M:%SZ) start $tag eps=$e K=$K N=$N rtol_read=$rr worker $$ $(grep Cpus_allowed_list /proc/$$/status | tr -s '\t' ' ')" >> "$LOG"
  $PY -B b6_maps.py "$e" "$K" "$N" delays_robust.json "$S/maps_${tag}.npz" "$rr" >> "$LOG" 2>&1
  echo "$(date -u +%H:%M:%SZ) end $tag rc=$?" >> "$LOG"
done
