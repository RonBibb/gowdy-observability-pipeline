#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
/usr/bin/time -v $PY -B h2_cert.py cell 3/10000 0 8 23/10:231/100 15693/10000:16073/10240 --n0=256 > cells/final_ctrl_pos_lam0_e3e-4.json 2> logs/final_ctrl_pos_lam0_e3e-4.err
/usr/bin/time -v $PY -B h2_cert.py cell 1/10000 747/10000 8 7849/5000:7859/5000 --split0 > cells/final_ctrl_neg_lam0.0747_e1e-4.json 2> logs/final_ctrl_neg_lam0.0747_e1e-4.err
/usr/bin/time -v $PY -B h2_cert.py cell 1/10000 3/100 8 7849/5000:7859/5000 --split0 --goal=9/20 > cells/final_cell_pi2_lam0.03_e1e-4.json 2> logs/final_cell_pi2_lam0.03_e1e-4.err
/usr/bin/time -v $PY -B h2_cert.py cell 3/10000 3/100 8 7849/5000:7859/5000 --split0 --goal=9/20 > cells/final_cell_pi2_lam0.03_e3e-4.json 2> logs/final_cell_pi2_lam0.03_e3e-4.err
/usr/bin/time -v $PY -B h2_cert.py cell 31/100000 3/100 8 7849/5000:7859/5000 --split0 --goal=9/20 > cells/cell_pi2_lam0.03_e31e-5.json 2> logs/cell_pi2_lam0.03_e31e-5.err
for L in 1/100 1/50 1/20; do
  tag=$(echo $L | tr / _)
  /usr/bin/time -v $PY -B h2_cert.py cell 3/10000 $L 8 7849/5000:7859/5000 --split0 --goal=3/20 > cells/lamscan_pi2_e3e-4_lam$tag.json 2> logs/lamscan_pi2_e3e-4_lam$tag.err
done
