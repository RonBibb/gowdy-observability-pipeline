"""Scan of the reverse-Duhamel inequality over the delay (no time integration).

For each delay: kappa_free (free multipliers, K<=512 plus windows at the convergent denominators of d/pi
up to 2e5), the free-frozen correction 2(exp(2d(dD0+D1))-1) at the given eps, and the eps-independent
leading part of n.  Usage: python -B scan_backward.py <eps> > out.json
"""
import json
import math
import platform
import sys
import time

import numpy as np

from ernst_background import Ernst, golden_delay, first_node_gap
from backward_estimate import kappa_free, kappa_free_windows, perturbation_constants, turning_bound


def cf_denominators(x, limit):
    """Convergent denominators of x in (0,1) (float64 continued fraction, reliable to ~1e7)."""
    qs, q_m2, q_m1 = [], 0, 1
    y = x
    for _ in range(60):
        if y == 0:
            break
        y = 1.0 / y
        a_n = int(math.floor(y))
        y -= a_n
        q = a_n * q_m1 + q_m2
        q_m2, q_m1 = q_m1, q
        if q > limit:
            break
        qs.append(q)
    return qs


if __name__ == "__main__":
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.12
    t0 = time.time()
    bg = Ernst(eps=eps)
    gap = first_node_gap(bg)
    delays = sorted(set([float(x) for x in np.linspace(0.02, 0.76, 38)] + [golden_delay(16), golden_delay(48)]))
    rows = []
    for d in delays:
        consts = perturbation_constants(bg, d, n_t=41, n_theta=512)
        kf = kappa_free(bg, d, "free", [64, 512])
        nhat = kf.pop("_nhat")
        carriers = [q for q in cf_denominators(d / math.pi, 200000) if q > 100]
        win = kappa_free_windows(bg, d, "free", nhat, carriers)
        kmin = min([x["kappa_free"] for x in kf["ladder"]] + [w["window_kappa_free"] for w in win])
        corr = 2.0 * (math.exp(2.0 * d * (d * consts["D0_free"] + consts["D1"])) - 1.0)
        tb = turning_bound(bg, d, n_theta=2 ** 14)
        rows.append({"delay": d, "k0_d": bg.k0 * d, "kappa_free": kmin, "free_correction": corr,
                     "turning_lower_bound": tb["kappa_free_lower_bound"],
                     "sup_inner_nu_shift": tb["sup_abs_inner_nu_nu_shift_2d"],
                     "ratio": kmin / corr, "min_|U_th(c)|": kf["min_|U_th(c)|"],
                     "D0_free": consts["D0_free"], "D1": consts["D1"], "n_windows": len(win)})
    print(json.dumps({"platform": platform.platform(), "eps": eps, "first_node_gap": gap, "rows": rows,
                      "wall_seconds": time.time() - t0}, indent=1))
