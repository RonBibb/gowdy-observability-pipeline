"""Short-delay point certificates on the primary background (route 1, v2): d = 1/100, 1/50, 3/100 at several eps_max.

Usage: python -B short_points.py > short_points.json
"""
import json
import time
from fractions import Fraction

from nv_certificate import certify

t0 = time.time()
rows = []
for d in ("1/100", "1/50", "3/100"):
    for em in ("3/10000", "1/10000", "1/100000", "1/1000000"):
        try:
            o = certify(1, Fraction(2), Fraction(1, 5), Fraction(em), min(Fraction(em), Fraction(1, 10000)), d, s_list=(3,))
            rt = o["regular_time_uniform_eps_max"]
            rows.append({"delay": d, "eps_max": em, "s0_upper": o["leading_order"]["s0_upper"], "s_2d_upper": rt["s_2d_upper"],
                         "ratio_lower": rt["inequality"]["ratio_lower"], "holds": rt["inequality"]["holds"],
                         "eps_times_C_lam": rt["eps_times_C_lam"]})
        except AssertionError:
            rows.append({"delay": d, "eps_max": em, "holds": False,
                         "note": "s_2d bound >= 1: remainder term 2 eps r*/min|L| exceeds 1 - s0"})
print(json.dumps({"rows": rows, "wall_seconds": time.time() - t0}, indent=1))
