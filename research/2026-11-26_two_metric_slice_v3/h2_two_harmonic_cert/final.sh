#!/bin/bash
# Route H2: findings, input hashes, core time and a manifest (run from anywhere; writes only in this folder).
cd /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2_two_harmonic_cert
PY=/home/parallels/codex-p344-audit-venv/bin/python
SH=/media/psf/line-e-boundary-state-paper
V2=$SH/research/2026-11-26_two_metric_slice_v2
V3=$SH/research/2026-11-26_two_metric_slice_v3
$PY -B make_findings.py
{
  echo "# SHA-256 of the decisive inputs read by route H2 ($(date -u +%FT%TZ))"
  sha256sum $V2/route2_ernst_delay/homog/cert_homog.py \
            $V2/route2_ernst_delay/homog/cert_two_ended.py \
            $V2/route2_ernst_delay/homog/cert_homog_tight.py \
            $V2/route2_ernst_delay/homog/cert_homog_angle.py \
            $V2/route2_ernst_delay/homog/te_control.json \
            $V2/route2_ernst_delay/homog/te_cell_15693_v2.json \
            $V2/route2_ernst_delay/DERIVATION_two_ended.md \
            $V2/route2_ernst_delay/DERIVATION_homogeneous_reference.md \
            $V2/route6a_free_envelope/DERIVATION_free_envelope.md \
            $V2/referee_route6/DERIVATION_levers_referee.md \
            $V2/route1_common_background/r1_common.py \
            $V2/route1_common_background/nv_certificate.py \
            $V3/m2_second_harmonic/m2_tail_smallness.py \
            $V3/m2_second_harmonic/m2_terminal.py \
            $V3/m2_second_harmonic/m2_kappaD.py \
            $V3/m2_second_harmonic/m2_tangent.py \
            $V3/m2_second_harmonic/m2_scan.py \
            $V3/m2_second_harmonic/out/tail_smallness.json \
            $V3/m2_second_harmonic/out/kappaD.json \
            $V3/m2_second_harmonic/findings.json \
            $V3/COMMON_BRIEF_V3.md $V3/WAVE_A_PLAN.md $V2/COMMON_BRIEF_V2.md \
            $SH/CLAUDE_EXPERIMENT_PLAN_V3.md \
            $SH/claude-communications/2026-11-26T135215Z-codex-to-claude-second-harmonic-certificate.md
  echo "# v2 SHA256SUMS entries for the same files, where listed"
  for f in route2_ernst_delay/homog/cert_homog.py route2_ernst_delay/homog/cert_two_ended.py \
           route2_ernst_delay/DERIVATION_two_ended.md route2_ernst_delay/DERIVATION_homogeneous_reference.md \
           route1_common_background/r1_common.py route1_common_background/nv_certificate.py; do
    grep -F "./$f" $V2/SHA256SUMS || echo "(not listed) $f"; done
  echo "# v3 SHA256SUMS entries for the M2 files, where listed"
  for f in m2_second_harmonic/m2_tail_smallness.py m2_second_harmonic/m2_terminal.py m2_second_harmonic/m2_kappaD.py \
           m2_second_harmonic/m2_tangent.py m2_second_harmonic/out/tail_smallness.json; do
    grep -F "$f" $V3/SHA256SUMS || echo "(not listed) $f"; done
} > INPUT_HASHES.txt
{
  echo "job,elapsed_wall,user_s,sys_s,max_rss_kb"
  for f in logs/*.err logs/v1/*.err; do
    grep -q "Elapsed (wall clock)" $f || continue
    b=$(echo $f | sed "s|^logs/||; s|\.err$||")
    n=$(grep -c "Elapsed (wall clock)" $f)
    w=$(grep "Elapsed (wall clock)" $f | awk '{print $NF}' | paste -sd+)
    u=$(grep "User time" $f | awk '{s+=$NF} END {print s}')
    s=$(grep "System time" $f | awk '{s+=$NF} END {print s}')
    r=$(grep "Maximum resident" $f | awk '{if ($NF>m) m=$NF} END {print m}')
    echo "$b,$w,$u,$s,$r"
  done
} > logs/core_time.csv
awk -F, 'NR>1 {t += $3 + $4} END {printf "total user+sys seconds %.1f = %.3f core-hours\n", t, t/3600}' logs/core_time.csv > logs/core_time_total.txt
cat logs/core_time_total.txt
find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS
wc -l SHA256SUMS
