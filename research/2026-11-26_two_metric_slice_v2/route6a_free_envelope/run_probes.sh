#!/bin/bash
# outcome-2 probe cells (isolated cells near the expected floors), run in sequence by one process each series
# usage: run_probes.sh EPS "lo:hi:tag" ["lo:hi:tag" ...]
PY=/home/parallels/codex-p344-audit-venv/bin/python
S=/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6a
eps=$1; shift
e=$(echo $eps | tr / _)
for spec in "$@"; do
  IFS=: read lo hi tag <<< "$spec"
  $PY -B cert_fe.py cells $eps 2 $lo:$hi > cells/probe_${tag}_eps${e}.json 2> $S/probe_${tag}_eps${e}.err
done
