"""Route H2: obstruction curves in the (lambda, d) plane from the sampled kappa_D map (numerically observed).

usage: python -B h2_curves.py MAP_JSON OUT_JSON [V0_TOL] [KAPPA_TARGET]
Obstructions for a kappa_D-only configuration-D cell, per lambda of h2_kappa_map.py's output:
  * the leading walls d_-+ (x = 0, pi; exact roots of cos d +- 2 lam cos 2d = 0);
  * interior zeros of V0: local minima in d of the sampled min_theta |V0| below V0_TOL (default 3e-3, about the slope
    of |V0| in d times the grid step), farther than three grid steps from d_-+;
  * delays where the sampled kappa_D < KAPPA_TARGET (default 0.04, about Delta' + RHS at eps = 1e-4).
The predicted contiguous interval around pi/2 runs between the nearest obstruction on each side (to the grid step).
"""
import json
import math
import sys


def main(inp, out, v0tol, kt):
    d = json.load(open(inp))
    ds = d["d"]
    h = ds[1] - ds[0]
    rows = []
    for lam, r in sorted(d["lams"].items(), key=lambda kv: float(kv[0])):
        w = r["walls"]
        obs = [(w["d_minus"], "V0 wall x = 0"), (w["d_plus"], "V0 wall x = pi")]
        v, k = r["min_V0"], r["kappa_D"]
        for i in range(1, len(ds) - 1):
            if v[i] < v0tol and v[i] <= v[i - 1] and v[i] <= v[i + 1] and \
                    min(abs(ds[i] - w["d_minus"]), abs(ds[i] - w["d_plus"])) > 3 * h:
                obs.append((ds[i], "V0 interior zero"))
            if k[i] < kt:
                obs.append((ds[i], "kappa_D near-zero"))
        below = [o for o in obs if o[0] < math.pi / 2]
        above = [o for o in obs if o[0] > math.pi / 2]
        lo = max(below) if below else None
        hi = min(above) if above else None
        rows.append({"lam": float(lam), "d_minus": w["d_minus"], "d_plus": w["d_plus"],
                     "predicted_interval": [lo[0] if lo else None, hi[0] if hi else None],
                     "lower_obstruction": lo[1] if lo else None, "upper_obstruction": hi[1] if hi else None,
                     "kappa_at_pi2": float(k[min(range(len(ds)), key=lambda i: abs(ds[i] - math.pi / 2))])})
    json.dump({"v0_tol": v0tol, "kappa_target": kt, "grid_step": h, "rows": rows}, open(out, "w"), indent=1)
    for r in rows:
        if round(r["lam"] * 1000) % 10 == 0:
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], float(a[3]) if len(a) > 3 else 3e-3, float(a[4]) if len(a) > 4 else 0.04)
