#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
for L in 1/200 1/500; do
  tag=$(echo $L | tr / _)
  timeout 150 /usr/bin/time -v $PY -B h2_cert.py cell 1/10000 $L 8 7849/5000:7859/5000 --split0 > cells/lamscan_pi2_e1e-4_lam$tag.json 2> logs/lamscan_pi2_e1e-4_lam$tag.err
  echo "$L exit $?" >> logs/smalllam.out
done
