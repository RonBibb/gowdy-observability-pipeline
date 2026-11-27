#!/bin/bash
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6b
$PY -B r6b_iv.py an_K512_pi2.json iv_block_coefficient.json > logs/iv_block_coefficient.log 2>&1
$PY -B r6b_analyze.py $S/exp_K128_pi2_rtol1e-10.npz an_K128_rtol1e-10 gainsfast > logs/an_K128_rtol1e-10.log 2>&1
$PY -B r6b_analyze.py $S/exp_K128_pi2p001.npz an_K128_pi2p001 gainsfast > logs/an_K128_pi2p001.log 2>&1
$PY -B r6b_analyze.py $S/exp_K128_pi2m001.npz an_K128_pi2m001 gainsfast > logs/an_K128_pi2m001.log 2>&1
R6B_ZERO_KERNEL=1 $PY -B r6b_analyze.py $S/exp_K512_pi2.npz an_K512_pi2 gains > logs/an_K512_pi2_zeroker.log 2>&1
