"""Step 1: high-frequency Gramian along the whole circle and the principal infimum over carriers.

Usage: python -B run_gramian.py > gramian.json
"""
import json
import math
import platform
import sys
import time

import numpy as np

from ernst_background import Ernst, golden_delay
from principal import gramian, PrincipalOperator, principal_fields, ray_angles


def principal_infimum(bg, delay, J, channels, n_phi=2048, refine=6):
    op = PrincipalOperator(bg, delay, J)
    phis = 2 * np.pi * np.arange(n_phi) / n_phi
    vals = np.array([op.smallest(p, channels) for p in phis])
    i = int(np.argmin(vals))
    lo, hi = phis[i] - 2 * np.pi / n_phi, phis[i] + 2 * np.pi / n_phi
    best_phi, best = phis[i], vals[i]
    for _ in range(refine):
        grid = np.linspace(lo, hi, 41)
        v = np.array([op.smallest(p, channels) for p in grid])
        j = int(np.argmin(v))
        best_phi, best = grid[j], v[j]
        step = grid[1] - grid[0]
        lo, hi = best_phi - step, best_phi + step
    return {"J": J, "channels": list(channels), "infimum": float(best), "argmin_phi": float(best_phi),
            "max_over_phi": float(vals.max()), "median_over_phi": float(np.median(vals))}


if __name__ == "__main__":
    t0 = time.time()
    branch = sys.argv[1] if len(sys.argv) > 1 else "plus"
    bg = Ernst() if branch == "plus" else Ernst().other_branch()
    out = {"platform": platform.platform(), "branch": branch, "background": bg.__dict__}
    for label, m in (("primary", 16), ("secondary", 48)):
        d = golden_delay(m)
        entry = {"delay": d}
        g1 = gramian(bg, d, n_theta=2 ** 14, nodes=48)
        g2 = gramian(bg, d, n_theta=2 ** 14, nodes=96)
        g3 = gramian(bg, d, n_theta=2 ** 16 // 4, nodes=48)  # 2^16 over the circle = 2^14 per period
        entry["gramian"] = g1
        entry["quadrature_doubling_change_both_rows_J1"] = abs(
            g1["rows"]["both_rows"][1]["min_lambda"] - g2["rows"]["both_rows"][1]["min_lambda"])
        entry["grid_change_both_rows_J1"] = abs(
            g1["rows"]["both_rows"][1]["min_lambda"] - g3["rows"]["both_rows"][1]["min_lambda"])
        th = 2 * np.pi * np.arange(256) / (256 * bg.k0)
        pf = principal_fields(bg, d, th)
        entry["transport_summary"] = {"max_abs_rho": float(np.max(abs(pf["rho"]))),
                                      "mean_alpha_plus": float(np.mean(pf["alpha_p"])),
                                      "mean_alpha_minus": float(np.mean(pf["alpha_m"]))}
        infs = []
        for J in (8, 16, 32):
            for channels in (("orbit", "Rc", "Ra"), ("orbit", "Rc"), ("orbit", "Ra"), ("orbit",)):
                infs.append(principal_infimum(bg, d, J, channels, n_phi=1024 if J > 16 else 2048))
        entry["principal_infimum"] = infs
        out[label] = entry
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=2))
