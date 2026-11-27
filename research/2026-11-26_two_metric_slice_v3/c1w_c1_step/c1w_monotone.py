"""Route C1W control: route 1's variation bound var(r) = Background.nonlinear(s, C_s, r)["variation_upper"]
(v2 route1_common_background/explicit_constants.py, imported read-only) evaluated at r = r_s * 2^-k, k = 0..6,
to check that var(r)/r is nondecreasing in r (falsifier F4) and that var(r_s)/r_s reproduces the recorded L_s.
No constant is changed; the recorded C_s and r_s are read from explicit_constants.json.
Usage: python -B c1w_monotone.py > out/c1w_monotone.json
"""
import json
import os
import sys
import time
from fractions import Fraction

R1 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route1_common_background"
sys.path.insert(0, R1)
import explicit_constants as EC  # noqa: E402

t0 = time.time()
ref = json.load(open(os.path.join(R1, "explicit_constants.json")))
rows = []
for run in ref["primary"]:
    eps = Fraction(run["eps"])
    bg = EC.Background(1, 2, Fraction(1, 5), eps, "quarter")
    for s in (1, 3):
        Cs = [L for L in run["linear"]["levels"] if L["m"] == s][0]["C_m_upper"]
        nl = run[f"nonlinear_s{s}"]
        rs = Fraction(nl[f"radius_H{s}_lower"]).limit_denominator(10 ** 30)
        seq = []
        for k in range(0, 7):
            r = rs / 2 ** k
            out = bg.nonlinear(s, Cs, r)
            seq.append({"k": k, "r": float(r), "var_over_r": out["variation_over_r_upper"],
                        "variation": out["variation_upper"], "below_b_half": out["below_b_half"]})
        vals = [x["var_over_r"] for x in seq]                      # r decreasing along the list
        rows.append({"eps": run["eps"], "s": s, "C_s": Cs, "r_s_recorded": nl[f"radius_H{s}_lower"],
                     "L_s_recorded": nl["detail"]["variation_over_r_upper"], "seq": seq,
                     "nonincreasing_as_r_decreases": all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)),
                     "L_at_r_s_matches_record": abs(vals[0] - nl["detail"]["variation_over_r_upper"])
                     <= 1e-6 * nl["detail"]["variation_over_r_upper"],
                     "r_s_times_L_s_over_b_half": float(vals[0] * float(rs) * 2 * Cs)})
print(json.dumps({"rows": rows, "wall_seconds": time.time() - t0}, indent=1))
