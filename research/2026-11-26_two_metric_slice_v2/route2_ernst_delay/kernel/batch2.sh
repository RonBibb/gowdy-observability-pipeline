#!/bin/bash
# Sequential kernel-numerics batch 2 (one process at a time): small delays and the free high-frequency limit.
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd "$(dirname "$0")/.."
run() { local out=$1; shift; echo "$(date -u +%H:%M:%S) start $out" >> kernel/batch2.log; $PY -B kernel_numerics.py "$@" > kernel/$out.json 2> kernel/$out.stderr; echo "$(date -u +%H:%M:%S) done $out" >> kernel/batch2.log; }
echo "$(date -u +%H:%M:%S) start free_hf" >> kernel/batch2.log
$PY -B free_hf.py 512 64 0.0005 0.001 0.00117 0.002 0.004 0.008 0.0098837 0.03 0.0646178464212837 0.18904719148586374 > kernel/free_hf_M512.json 2> kernel/free_hf_M512.stderr
$PY -B free_hf.py 1024 64 0.001 0.008 > kernel/free_hf_M1024.json 2> kernel/free_hf_M1024.stderr
echo "$(date -u +%H:%M:%S) done free_hf" >> kernel/batch2.log
run svd_d002_N1024_M1024_s16 svd 0.002 1024 1024 16 0123
run svd_d002_N2048_M2048_s16 svd 0.002 2048 2048 16 13
run svd_d001_N2048_M2048_s8 svd 0.001 2048 2048 8 0123
run svd_d001_N4096_M4096_s8 svd 0.001 4096 4096 8 13
run svd_d001_N2048_M4096_s8 svd 0.001 2048 4096 8 13
run svd_d001_N2048_M2048_s16 svd 0.001 2048 2048 16 13
