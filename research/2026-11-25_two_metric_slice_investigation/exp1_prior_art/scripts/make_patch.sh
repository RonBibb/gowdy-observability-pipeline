#!/usr/bin/env bash
# Build attribution.patch from scratch copies and verify it. Never edits the clone.
set -euo pipefail
REPO=/mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo
E=$REPO/research/2026-11-25_two_metric_slice_investigation/exp1_prior_art
SC=/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp1_prior_art
MASTER_REL=research/2026-11-25_snapshot_observability/extensions/2026-11-25_nonlinear_snapshot_obstructions/continued_investigation/finite_time_observability.tex

test "$(git -C "$REPO" rev-parse HEAD)" = 136049f08c01fb8961fef21e3b731c1c44899a40
test -z "$(git -C "$REPO" status --porcelain --untracked-files=no)"

# 1. Edit a scratch copy and take the diff.
rm -rf "$SC/edit_copy"
cp -a "$REPO" "$SC/edit_copy"
(cd /tmp && python3 -I "$E/scripts/apply_attribution_edits.py" "$SC/edit_copy")
git -C "$SC/edit_copy" diff > "$E/attribution.patch"

# 2. Check the patch on a fresh pristine copy, apply it there, and re-check citations.
rm -rf "$SC/check_copy"
cp -a "$REPO" "$SC/check_copy"
rc=0
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "copy: $SC/check_copy at $(git -C "$SC/check_copy" rev-parse HEAD)"
  git -C "$SC/check_copy" apply --check -v "$E/attribution.patch" 2>&1 || rc=$?
  echo "git apply --check exit status: $rc"
} > "$E/git_apply_check.txt"
test "$rc" -eq 0
git -C "$SC/check_copy" apply "$E/attribution.patch"
git -C "$SC/check_copy" diff --stat >> "$E/git_apply_check.txt"

. /home/parallels/codex-p344-audit-venv/bin/activate
cd /tmp
taskset -c 0 python -I -B "$E/check_citations.py" "$REPO/$MASTER_REL" \
  --write-keys "$E/bib_keys_before.json" --json "$E/check_citations_before.json" \
  > "$E/check_citations_before.txt"
taskset -c 0 python -I -B "$E/check_citations.py" "$SC/check_copy/$MASTER_REL" \
  --baseline "$E/bib_keys_before.json" --write-keys "$E/bib_keys_after.json" \
  --json "$E/check_citations_after.json" > "$E/check_citations_after.txt"
tail -1 "$E/check_citations_before.txt"
tail -1 "$E/check_citations_after.txt"

# 3. The clone must still be unmodified.
test -z "$(git -C "$REPO" status --porcelain --untracked-files=no)"
echo "clone unmodified"
