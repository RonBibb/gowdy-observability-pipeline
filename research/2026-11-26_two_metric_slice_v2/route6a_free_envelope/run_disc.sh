#!/bin/bash
# usage: run_disc.sh d eps   (one discriminator job; stderr/stdout to scratch)
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6a
$PY -B discriminator.py $1 $2 disc/disc_d$1_e$2.json > $S/disc_d$1_e$2.out 2> $S/disc_d$1_e$2.err
