#!/bin/bash
# Small-delay kernel runs with the grid sized for the sharp terminal normal (walls of width ~ alpha/beta/k0).
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd "$(dirname "$0")/.."
run() { local out=$1; shift; echo "$(date -u +%H:%M:%S) start $out" >> kernel/batch3.log; $PY -B kernel_numerics.py "$@" > kernel/$out.json 2> kernel/$out.stderr; echo "$(date -u +%H:%M:%S) done $out" >> kernel/batch3.log; }
$PY -B pair_check.py > pair_check.json 2> pair_check.stderr
run svd_d002_N2048_M4096_s16 svd 0.002 2048 4096 16 1
run svd_d002_N2048_M8192_s16 svd 0.002 2048 8192 16 1
run svd_d001_N4096_M8192_s16 svd 0.001 4096 8192 16 1
