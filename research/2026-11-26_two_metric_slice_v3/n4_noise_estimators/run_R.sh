#!/bin/bash
# Route N4: main S2 (half turn against d_{8,4}) for the given bands, then the follow-ups. One process at a time.
set -u
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/n4_noise_estimators
PY=/home/parallels/codex-p344-audit-venv/bin/python
mkdir -p logs out
for K in "$@"; do
  if [ "$K" = "extra" ]; then
    date -u +"%FT%TZ start extra" >> logs/queue.log
    $PY -B n4_analyze.py extra out/n4_extra.json >> logs/extra.log 2>> logs/extra.err
    date -u +"%FT%TZ end extra rc=$?" >> logs/queue.log
  else
    date -u +"%FT%TZ start studyR K=$K" >> logs/queue.log
    $PY -B n4_analyze.py studyR $K out/n4R_K$K >> logs/studyR_K$K.log 2>> logs/studyR_K$K.err
    date -u +"%FT%TZ end studyR K=$K rc=$?" >> logs/queue.log
  fi
done
