#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
/usr/bin/time -v $PY -B h2_lam_cover.py 1/10000 19/250 19/50 1/100 1/4000 8 7849/5000:7859/5000 --goal=3/20 > cells/lamcover_pi2_e1e-4_0.076-0.38.json 2> logs/lamcover_pi2_e1e-4_0.076-0.38.err
/usr/bin/time -v $PY -B h2_lam_cover.py 1/10000 1/1000 1/50 1/200 1/16000 8 7849/5000:7859/5000 --goal=3/20 > cells/lamcover_pi2_e1e-4_0.001-0.02.json 2> logs/lamcover_pi2_e1e-4_0.001-0.02.err
for E in 1/1000 3/1000 1/100; do
  tag=$(echo $E | tr / _)
  /usr/bin/time -v $PY -B h2_cert.py cell $E 3/100 8 7849/5000:7859/5000 --split0 --goal=3/20 > cells/cell_pi2_lam0.03_e$tag.json 2> logs/cell_pi2_lam0.03_e$tag.err
done
