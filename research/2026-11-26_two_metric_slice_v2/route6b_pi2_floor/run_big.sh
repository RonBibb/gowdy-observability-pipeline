#!/bin/bash
# Route 6B: sector-E gains up to K = 2048 at eps = $1 (output big_e$2.json)
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6b
$PY -B r6b_big.py $S/exp_K1024_pi2.npz big_e$2.json 1024,1280,1536,1792,2048 $1 \
  $S/chunk_1025_1280.npz $S/chunk_1281_1536.npz $S/chunk_1537_1792.npz $S/chunk_1793_2048.npz > logs/big_e$2.log 2>&1
