#!/bin/bash
# Sequential kernel-numerics batch (one process at a time).
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd "$(dirname "$0")/.."
run() { local out=$1; shift; echo "$(date -u +%H:%M:%S) start $out" >> kernel/batch1.log; $PY -B kernel_numerics.py "$@" > kernel/$out.json 2> kernel/$out.stderr; echo "$(date -u +%H:%M:%S) done $out" >> kernel/batch1.log; }
run svd_d16_N128_M256_s32 svd 0.18904719148586374 128 256 32 0123
run svd_d008_N512_M512_s16 svd 0.008 512 512 16 0123
run svd_d008_N1024_M1024_s16 svd 0.008 1024 1024 16 0123
run svd_d008_N1024_M2048_s16 svd 0.008 1024 2048 16 0123
run svd_d008_N1024_M1024_s32 svd 0.008 1024 1024 32 0123
run svd_d008_N2048_M2048_s16 svd 0.008 2048 2048 16 0123
