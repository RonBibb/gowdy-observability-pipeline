#!/bin/bash
# After box 2: a third box for (17) at small amplitude, then kernel runs at the two certification stops.
PY=/home/parallels/codex-p344-audit-venv/bin/python
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route2_ernst_delay
while kill -0  2>/dev/null; do timeout 5 tail -f /dev/null; done
echo "$(date -u +%H:%M:%S) start box flat 3 (d 0.01-0.25, eps 0.02-0.10)" >> box.log
$PY -B cert_delay.py box flat 0.01 0.25 0.02 0.10 4 > box_flat_d001-025_eps002-010.json 2> box_flat_d001-025_eps002-010.stderr
echo "$(date -u +%H:%M:%S) done box flat 3" >> box.log
run() { local out=$1; shift; echo "$(date -u +%H:%M:%S) start $out" >> kernel/batch5.log; $PY -B kernel_numerics.py "$@" > kernel/$out.json 2> kernel/$out.stderr; echo "$(date -u +%H:%M:%S) done $out" >> kernel/batch5.log; }
run svd_d0098837_N1024_M2048_s16 svd 0.0098837 1024 2048 16 0123
run svd_d00124694_N4096_M8192_s16 svd 0.0012469 4096 8192 16 1
