#!/bin/bash
# Route 6B process-2 queue: weakest directions (K = 512), detuning scan (K = 256), high-frequency remainder check.
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6b
$PY -B r6b_analyze.py $S/exp_K512_pi2.npz an_K512_dirs directions p1fix > logs/an_K512_dirs.log 2>&1
for dl in 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 -1e-5; do
  $PY -B r6b_expand.py 256 "pi/2+($dl)" $S/exp_K256_det$dl.npz > logs/exp_K256_det$dl.log 2>&1
  $PY -B r6b_analyze.py $S/exp_K256_det$dl.npz an_K256_det$dl gainsfast > logs/an_K256_det$dl.log 2>&1
done
$PY -B r6b_hfcheck.py $S/exp_K512_pi2.npz hfcheck_pi2.json 4 16 64 200 400 -- 0.001 0.002 > logs/hfcheck_pi2.log 2>&1
