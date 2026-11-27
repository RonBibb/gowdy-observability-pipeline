#!/bin/bash
# Rebuild ernst_node_two_metrics.patch from the clean committed sources at 136049f.
set -e
REPO=/mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo
SUB=$REPO/research/2026-11-25_two_metric_slice_investigation/exp3_inhomogeneous
S=/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous
REL=research/2026-11-25_snapshot_observability/extensions/2026-11-25_nonlinear_snapshot_obstructions/continued_investigation
test "$(git -C $REPO rev-parse HEAD)" = 136049f08c01fb8961fef21e3b731c1c44899a40
git -C $REPO diff --quiet
rm -rf $S/patchwork
mkdir -p $S/patchwork/a/$REL $S/patchwork/b/$REL
for f in full_metric_holonomy.tex finite_time_observability.tex; do
  git -C $REPO show HEAD:$REL/$f > $S/patchwork/a/$REL/$f
  cp $S/patchwork/a/$REL/$f $S/patchwork/b/$REL/$f
done
cat $SUB/ernst_node_insert.tex >> $S/patchwork/b/$REL/full_metric_holonomy.tex
python3 - "$S/patchwork/b/$REL/finite_time_observability.tex" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
old = """The metric gradient can restore an energy estimate at
irrational time gaps where orbit fields alone fail.
"""
new = """The metric gradient can restore an energy estimate at
irrational time gaps where orbit fields alone fail.
For one explicit history of an exact rank-two pair, at its
common node and two certified later delays, the later
induced metric with the initial orbit fields bounds both
initial velocities in every $H^s$ and gives a local inverse
for $s\\ge1$.
"""
assert old in s
open(p, "w").write(s.replace(old, new))
EOF
cd $S/patchwork
{
cat <<'EOF'
Proposed manuscript change (proposal only; not applied). Change list:
1. finite_time_observability.tex, abstract after l. 40: one sentence, restricted to the stated history and
   the two certified delays: the later induced metric with the initial orbit fields bounds both initial
   velocities in every H^s and gives a local inverse for s >= 1.
2. full_metric_holonomy.tex, after l. 366 (end of section sec:full-metric-holonomy): new paragraph
   "Two full metrics at the common node of the Ernst pair" with M0 displayed in full (including
   -(omega_t^2 - omega_theta^2) I and the on-shell form of d_t omega_t - d_theta omega_theta) and
   |omega| = (omega_t^2 + omega_theta^2)^{1/2}; Proposition prop:ernst-node-metrics: under "U_theta(c)
   has no zero" and (ernst-reverse), the linear estimate for every s >= 0 (no momentum condition, no
   early coefficients), and for s >= 1 a local Lipschitz inverse on the momentum-constraint subspace.
   Proof: kernel exclusion through the linearized relation lambda_theta = -2t<U_t,U_theta> at c; the
   elementary free-gain bound; reverse Duhamel; the second reverse part's terminal velocity in Z carries
   V(c)/(2c) - omega_t(c) J V(c); H^s by induction with the SAME (ernst-reverse); C^1 step needs s >= 1;
   the constraint subspace is linear at any fixed initial position. A paragraph lists which conditions
   are used (V(a)=0, V(c)=0, dlambda_theta(c)=0, no zero of U_theta(c), the inequality), notes that
   the node and nodal gap are not used, that 2k0 d not in pi Z and gq u(c)u'(c) != 0 are sufficient at
   small eps, and that the inequality fails for d <= 0.008 at eps = 0.12. Certified constants as before
   (certificate_reverse.json); the s-dependent D0 + 2s sup|d_theta omega_theta| variant is removed.
Checked with git apply --check on a clean clone at 136049f. Not built (no TeX on linux.vm).
The thick-sandwich attribution (O Murchadha-Roszkowski) is left to the Experiment 1 patch.

EOF
diff -u a/$REL/finite_time_observability.tex b/$REL/finite_time_observability.tex || true
diff -u a/$REL/full_metric_holonomy.tex b/$REL/full_metric_holonomy.tex || true
} > $SUB/ernst_node_two_metrics.patch
git -C $REPO apply --check $SUB/ernst_node_two_metrics.patch && echo APPLY_CHECK_OK_ON_CLEAN_136049f
git -C $REPO status --short | head -3
grep -c '^+' $SUB/ernst_node_two_metrics.patch
