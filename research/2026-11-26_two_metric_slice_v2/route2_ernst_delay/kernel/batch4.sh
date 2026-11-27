#!/bin/bash
# Wave-packet probes: carrier k = round(pi m / d) at the box centre th* = 0 (k0 th* = 0), Gaussian widths L in th.
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd "$(dirname "$0")/.."
run() { local out=$1; shift; echo "$(date -u +%H:%M:%S) start $out" >> kernel/batch4.log; $PY -B kernel_numerics.py "$@" > kernel/$out.json 2> kernel/$out.stderr; echo "$(date -u +%H:%M:%S) done $out" >> kernel/batch4.log; }
run probe_d0008_th0 probe 0.008 1,2,4,8,16 8192 64 0.0
run probe_d0001_th0 probe 0.001 1,2,4,8,16 32768 64 0.0
