"""Principal-only scans: Gramian and principal infimum versus delay and amplitude (no time integration).

Usage: python -B scan_delay.py delay|eps > out.json
"""
import json
import math
import platform
import sys
import time

import numpy as np

from ernst_background import Ernst, golden_delay, first_node_gap
from principal import gramian, PrincipalOperator


def infimum(bg, d, J=16, channels=("orbit", "Rc", "Ra"), n_phi=512):
    op = PrincipalOperator(bg, d, J)
    phis = 2 * np.pi * np.arange(n_phi) / n_phi
    vals = np.array([op.smallest(p, channels) for p in phis])
    i = int(np.argmin(vals))
    lo, hi = phis[i] - 2 * np.pi / n_phi, phis[i] + 2 * np.pi / n_phi
    best = vals[i]
    for _ in range(4):
        grid = np.linspace(lo, hi, 21)
        v = np.array([op.smallest(p, channels) for p in grid])
        j = int(np.argmin(v)); best = v[j]
        step = grid[1] - grid[0]; lo, hi = grid[j] - step, grid[j] + step
    return float(best)


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    rows = []
    if mode == "delay":
        bg = Ernst()
        gap = first_node_gap(bg)
        for d in np.linspace(0.01, 0.77, 77):
            g = gramian(bg, float(d), n_theta=2 ** 12, J_max=4)
            rows.append({"delay": float(d), "two_k0_d_over_pi": float(2 * bg.k0 * d / math.pi),
                         "u_c": float(bg.seed_phase(bg.a + d)[0]),
                         "gramian_both_J1": g["rows"]["both_rows"][1]["min_lambda"],
                         "gramian_both_J4": g["rows"]["both_rows"][4]["min_lambda"],
                         "gramian_terminal_J1": g["rows"]["terminal_row"][1]["min_lambda"],
                         "gramian_terminal_J4": g["rows"]["terminal_row"][4]["min_lambda"],
                         "principal_inf_two_full_metrics": infimum(bg, float(d)),
                         "principal_inf_terminal_metric": infimum(bg, float(d), channels=("orbit", "Rc"))})
        out = {"first_node_gap": gap}
    else:
        d = golden_delay(16)
        for eps in (0.015, 0.03, 0.06, 0.12, 0.24, 0.48):
            bg = Ernst(eps=eps)
            g = gramian(bg, d, n_theta=2 ** 12, J_max=2)
            rows.append({"eps": eps, "gramian_both_J1": g["rows"]["both_rows"][1]["min_lambda"],
                         "principal_inf_two_full_metrics": infimum(bg, d, J=24),
                         "principal_inf_terminal_metric": infimum(bg, d, J=24, channels=("orbit", "Rc"))})
        out = {"delay": d}
    out.update({"platform": platform.platform(), "mode": mode, "rows": rows, "wall_seconds": time.time() - t0})
    print(json.dumps(out, indent=1))
