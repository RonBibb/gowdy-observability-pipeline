#!/usr/bin/env python3
"""Route B6: eps = 0 kernels inside route H2's half-turn cell [7849/5000, 7859/5000] for k <= KMAX, and their first-order
eps > 0 peaks (numerically observed, float; the referee interval-certifies the zeros for k <= 64).

usage: python -B b6_cell_peaks.py KMAX OUT.json
For each k: every sign change of u_k(2 + d) on a grid of step 0.02/k over the cell, refined by brentq; then the first-order
lift L*_k (b6_lift_table.lift), A_k, and the predicted peak eps C_v -> L*_k and FWHM 2 sqrt(3) A_k eps / L*_k.
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1, y0, y1

import b6_lift_table as LT

LO, HI = 7849 / 5000, 7859 / 5000


def u(k, d):
    t = 2 + d
    return math.pi * (j0(2 * k) * y0(k * t) - y0(2 * k) * j0(k * t))


def main(kmax, outp):
    rows = []
    for k in range(1, kmax + 1):
        g = np.linspace(LO, HI, max(50, int(0.01 * k * 400)) + 1)
        v = [u(k, x) for x in g]
        for i in range(len(g) - 1):
            if v[i] * v[i + 1] < 0:
                z = brentq(lambda x: u(k, x), g[i], g[i + 1], xtol=1e-15, rtol=1e-15)
                c = 2 + z
                ud = math.pi * k * (-j0(2 * k) * y1(k * c) + y0(2 * k) * j1(k * c))
                A = 2 * abs(j0(2 * k)) / (abs(ud) * math.sqrt(1 + k * k) * math.sqrt(1 + 2 * k * k))
                x = LT.lift(k, z)
                rows.append({"k": k, "d_star": z, "d_minus_pi2": z - math.pi / 2,
                             "mcmahon_pi2_minus_x_over_8k2": math.pi / 2 - (0.5 - 1 / c) / (8 * k * k) - z,
                             "A_k": A, "Lstar": x["Lstar"], "peak_eps_1e-4": x["Lstar"] / 1e-4,
                             "peak_eps_3e-4": x["Lstar"] / 3e-4, "FWHM_over_eps": 2 * math.sqrt(3) * A / x["Lstar"]})
    ks = [r["k"] for r in rows]
    out = {"cell": [LO, HI], "kmax": kmax, "n_zeros": len(rows), "ks": ks, "all_even": all(k % 2 == 0 for k in ks),
           "largest_first_order_peak": max(rows, key=lambda r: r["Lstar"]) if rows else None, "rows": rows}
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for r in rows[:8]:
        print(r["k"], round(r["d_star"], 9), "%.3e" % r["d_minus_pi2"], "L*=%.5f" % r["Lstar"], "A=%.5f" % r["A_k"])


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
