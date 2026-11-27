#!/bin/bash
# Route S, wave D: offline final tests (s_ub3.py) on the Gamma dumps, then the band-split elimination for each
# certified (s, mu). Launched in the pinned shell; at most 3 s_ub3 processes at a time.
PY=/home/parallels/codex-p344-audit-venv/bin/python; SC=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/s
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps
run() { e=$1; s=$2; shift 2; $PY -B s_ub3.py evidence/ub3_K64_Kr16_e${e}_s${s}.json $SC/g3_e${e}_s${s}.npz 16 "$@" > logs/ub3_e${e}_s${s}.out 2>&1; }
run 3e-4 2.6 20 12 & echo $! > logs/ub3_a.pid
run 3e-4 2.2 20 12 & echo $! > logs/ub3_b.pid
run 1e-4 2.6 8 5 & echo $! > logs/ub3_c.pid
wait $(cat logs/ub3_a.pid) $(cat logs/ub3_b.pid) $(cat logs/ub3_c.pid)
run 1e-4 2.2 8 5
for e in 3e-4 1e-4; do
  for s in 2.6 2.2; do
    f=evidence/ub3_K64_Kr16_e${e}_s${s}.json
    [ -f $f ] || continue
    $PY -B s_ub3elim.py $SC/ri_from_ub3_e${e}_s${s}.json $f logs/ri3b_dump_e${e}.out
    $PY -B s_elim3.py evidence/elim3_K64_Kr16_e${e}_s${s}.json $SC/ri_from_ub3_e${e}_s${s}.json evidence/sa_tele3_s3.json evidence/sa_tele3_highband_s3.json
  done
done
echo DONE $(date -u +%FT%TZ)
