#!/usr/bin/env python3
"""Route B6: float sanity check of the proved statement 'every d = p pi/q with q <= 40 is a good delay at eps = 0'.

usage: python -B b6_rational_check.py OUT.json
For every reduced p/q with q <= 40 and 0.04 < p pi/q < 2.96: C_v^{(K)}(d) = max_{k <= K} R_k(d) in floats (K = 4000), the
smallest |u_k(c)| k (a proxy for |sin phi_k|), and the analytic bound sup_k (c/pi)^{1/2} k^{-3/2}/sin(dist_lower_k) with
dist_lower_k = Delta_lo/k (q | k) or pi/q - 0.0781/k (q not dividing k). Numerically observed; the statement itself is proved
in DERIVATION_B6.md section 2.4.
"""
import json
import math
import sys
from math import gcd

import numpy as np
from scipy.special import j0, y0

K = 4000
ks = np.arange(1, K + 1)
J2 = j0(2 * ks)
Y2 = y0(2 * ks)
rows = []
for q in range(1, 41):
    for p in range(1, 4 * q):
        if gcd(p, q) != 1:
            continue
        d = p * math.pi / q
        if not (0.04 < d < 2.96):
            continue
        c = 2 + d
        u = math.pi * (J2 * y0(ks * c) - Y2 * j0(ks * c))
        R = 2 * np.abs(J2) / (np.abs(u) * np.sqrt(1 + ks ** 2.0) * np.sqrt(1 + 2 * ks ** 2.0))
        R0 = 1 / (math.sqrt(2) * math.log(c / 2))
        B = 0.25 * (0.5 - 1 / c)
        lam = B / (ks + np.sqrt(ks ** 2.0 + 1 / 16)) - (1 / 16) * (0.25 - 1 / c ** 2) / ks ** 2.0
        div = (ks % q) == 0
        dist = np.where(div, lam, math.pi / q - 0.0781 / ks)
        bound = math.sqrt(c / math.pi) * ks ** -1.5 / np.sin(dist)
        rows.append({"p": p, "q": q, "d": d, "Cv_K4000": float(max(R0, R.max())), "argmax_k": int(ks[np.argmax(R)]) if R.max() > R0 else 0,
                     "min_dist_lower": float(dist.min()), "analytic_sup_bound": float(max(R0, bound.max())),
                     "bound_holds_on_sample": bool(np.all(R <= bound * (1 + 1e-9)))})
out = {"doc": __doc__.split("\n\n")[0], "n": len(rows), "all_bounds_hold": all(r["bound_holds_on_sample"] for r in rows),
       "all_dist_positive": all(r["min_dist_lower"] > 0 for r in rows),
       "max_Cv": max(rows, key=lambda r: r["Cv_K4000"]), "rows": rows}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
top = sorted(rows, key=lambda r: -r["Cv_K4000"])[:8]
print([(r["p"], r["q"], round(r["d"], 5), round(r["Cv_K4000"], 3), r["argmax_k"]) for r in top])
