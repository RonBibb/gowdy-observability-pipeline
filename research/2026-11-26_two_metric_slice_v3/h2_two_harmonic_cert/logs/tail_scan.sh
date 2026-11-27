#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
R1=/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route1_common_background
for L in 1/100 1/50 1/20 7/100 37/500 19/250 2/25 1/10 3/20 1/5 3/10 19/50; do
  tag=$(echo $L | tr / _)
  /usr/bin/time -v $PY -B h2_tail.py $R1 out/tail_lam$tag.json $L 1/10000 3/10000 > logs/tail_lam$tag.out 2> logs/tail_lam$tag.err
done
