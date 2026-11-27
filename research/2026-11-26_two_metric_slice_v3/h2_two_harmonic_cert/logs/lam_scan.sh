#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
for L in 1/100 1/50 1/20 7/100 37/500 3/40 19/250 2/25 1/10 3/20 1/5 3/10 19/50; do
  tag=$(echo $L | tr / _)
  /usr/bin/time -v $PY -B h2_cert.py cell 1/10000 $L 8 7849/5000:7859/5000 --split0 --goal=3/20 > cells/lamscan_pi2_e1e-4_lam$tag.json 2> logs/lamscan_pi2_e1e-4_lam$tag.err
done
