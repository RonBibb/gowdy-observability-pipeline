#!/bin/bash
# Route 6B controls: d = pi/4 and pi/2 +- 0.01 expansions (K = 128), full-tangent entrywise check (K = 16).
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6b
$PY -B r6b_expand.py 128 'pi/4' $S/exp_K128_quarter.npz > logs/exp_K128_quarter.log 2>&1
$PY -B r6b_expand.py 128 'pi/2-0.01' $S/exp_K128_pi2m001.npz > logs/exp_K128_pi2m001.log 2>&1
$PY -B r6b_expand.py 128 'pi/2+0.01' $S/exp_K128_pi2p001.npz > logs/exp_K128_pi2p001.log 2>&1
$PY -B r6b_fullcheck.py 16 64 'pi/2' fullcheck_K16_pi2.json 0.001 0.002 0.004 > logs/fullcheck_K16_pi2.log 2>&1
$PY -B r6b_expand.py 128 'pi/2' $S/exp_K128_pi2_rtol1e-10.npz 1e-10 > logs/exp_K128_pi2_rtol1e-10.log 2>&1
