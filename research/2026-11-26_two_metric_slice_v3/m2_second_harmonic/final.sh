#!/bin/bash
# Final tables, findings, input hashes, core time and a manifest for route M2.
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/m2_second_harmonic
PY=/home/parallels/codex-p344-audit-venv/bin/python
SH=/media/psf/line-e-boundary-state-paper
V2=$SH/research/2026-11-26_two_metric_slice_v2
$PY -B m2_summary.py > logs/summary_final.txt
$PY -B make_findings.py
{
  echo "# SHA-256 of the decisive inputs read by route M2 ($(date -u +%FT%TZ))"
  sha256sum $V2/route34_measurements_noise/r1_tangent.py \
            $V2/route34_measurements_noise/w4_scan.py \
            $V2/route34_measurements_noise/wave4/zero_e0.01_K128.json \
            $V2/route34_measurements_noise/wave4/zero_e0.01_K32_gbs.json \
            $V2/route34_measurements_noise/wave4/floor_e0.01_K64.json \
            $V2/route1_common_background/r1_common.py \
            $V2/route1_common_background/nv_certificate.py \
            $V2/route1_common_background/nv_K1_a2.json \
            $V2/referee_route1/ref_smallness_composition.json \
            $V2/route2_ernst_delay/DERIVATION_two_ended.md \
            $V2/route2_ernst_delay/homog/te_grow_pi2_below_v2.json \
            $V2/route2_ernst_delay/homog/te_grow_pi2_above_split0.json \
            $SH/research/2026-11-26_two_metric_slice_v3/COORDINATOR_NOTES.md \
            $SH/research/2026-11-26_two_metric_slice_v3/COMMON_BRIEF_V3.md \
            $SH/CLAUDE_EXPERIMENT_PLAN_V3.md
  echo "# v2 SHA256SUMS entries for the same files, where listed"
  for f in route34_measurements_noise/r1_tangent.py route34_measurements_noise/wave4/zero_e0.01_K128.json \
           route1_common_background/r1_common.py route1_common_background/nv_certificate.py \
           route2_ernst_delay/DERIVATION_two_ended.md; do grep -F "$f" $V2/SHA256SUMS || echo "(not listed) $f"; done
} > INPUT_HASHES.txt
{
  echo "job,elapsed_wall,user_s,sys_s,max_rss_kb"
  for f in logs/*.stderr; do
    b=$(basename $f .stderr)
    w=$(grep "Elapsed (wall clock)" $f | awk '{print $NF}')
    u=$(grep "User time" $f | awk '{print $NF}')
    s=$(grep "System time" $f | awk '{print $NF}')
    r=$(grep "Maximum resident" $f | awk '{print $NF}')
    echo "$b,$w,$u,$s,$r"
  done
} > logs/core_time.csv
awk -F, 'NR>1 {t += $3 + $4} END {printf "total user+sys seconds %.1f = %.3f core-hours\n", t, t/3600}' logs/core_time.csv > logs/core_time_total.txt
cat logs/core_time_total.txt
find . -type f ! -name SHA256SUMS ! -path './queue/*' ! -path './running/*' | sort | xargs sha256sum > SHA256SUMS
wc -l SHA256SUMS
