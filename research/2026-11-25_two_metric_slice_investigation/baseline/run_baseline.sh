#!/usr/bin/env bash
# Baseline from CLAUDE_EXPERIMENT_PLAN.md, run from anywhere inside the checkout.
set -u
ROOT=$(git rev-parse --show-toplevel)
OUT="$ROOT/research/2026-11-25_two_metric_slice_investigation/baseline"
CI="$ROOT/research/2026-11-25_snapshot_observability/extensions/2026-11-25_nonlinear_snapshot_obstructions/continued_investigation"
cd "$ROOT"
{
  echo "started_utc $(date -u '+%FT%TZ')"
  echo "hostname $(hostname)"
  echo "uname $(uname -sm)"
  echo "head $(git rev-parse HEAD)"
  echo "tracked_changes_before_run $(git status --porcelain --untracked-files=no | wc -l)"
  . /home/parallels/codex-p344-audit-venv/bin/activate
  echo "python $(python -V 2>&1)"
  python -m pip freeze | grep -Ei '^(numpy|scipy|mpmath|sympy)=='
  python -c 'import numpy as np; f=np.finfo(np.longdouble); print("longdouble_bits", f.bits, "eps", f.eps)'
} > "$OUT/environment.txt" 2>&1
(cd reproduction && sha256sum -c SHA256SUMS > "$OUT/sha256_check.txt" 2>&1; echo "exit $?" >> "$OUT/sha256_check.txt")
. /home/parallels/codex-p344-audit-venv/bin/activate
cd "$CI"
mkdir -p build/replay
t0=$(date +%s)
OPENBLAS_NUM_THREADS=1 python -B check_long_delay_metric.py > build/replay/long_delay_metric_checks.json 2> "$OUT/long_delay.stderr" &
LD=$!
OPENBLAS_NUM_THREADS=1 python -B run_replay.py > "$OUT/run_replay.stdout" 2> "$OUT/run_replay.stderr"
echo "run_replay_exit $? seconds $(( $(date +%s) - t0 ))" >> "$OUT/environment.txt"
wait $LD
echo "long_delay_exit $? seconds $(( $(date +%s) - t0 ))" >> "$OUT/environment.txt"
echo "finished_utc $(date -u '+%FT%TZ')" >> "$OUT/environment.txt"
