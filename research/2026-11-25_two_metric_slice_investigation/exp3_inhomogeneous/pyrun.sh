#!/bin/bash
# Usage: pyrun.sh <cpu-list> <stdout-file> <script.py> [args...]
# Runs from the exp3 subfolder with the audit venv, one BLAS thread, pinned CPUs.
set -e
SUB=/mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo/research/2026-11-25_two_metric_slice_investigation/exp3_inhomogeneous
cd "$SUB"
. /home/parallels/codex-p344-audit-venv/bin/activate
cpus="$1"; out="$2"; shift 2
exec taskset -c "$cpus" env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B "$@" > "$out" 2> "${out%.json}.stderr"
