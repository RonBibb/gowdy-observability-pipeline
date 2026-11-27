"""Route H2: sampled kappa_D (eps -> 0 geometry) on a delay grid for several lam, with the leading walls
(numerically observed; M2's m2_kappaD.leading on 32768 theta points).

usage: python -B h2_kappa_map.py M2_DIR OUT_JSON LAM1,LAM2,... D_LO D_HI N
Also reports, per lam, min_theta |V0| on the grid and the leading walls d_-+ (roots of cos d +- 2 lam cos 2d = 0).
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, sys.argv[1])
import m2_kappaD as KD  # noqa: E402
import m2_terminal as T  # noqa: E402


def main(out, lams, dlo, dhi, n):
    ds = np.linspace(dlo, dhi, n)
    lead = []
    for d in ds:
        c = T.A0 + d
        p1, _ = T.pk(1, c)
        p2, _ = T.pk(2, c)
        lead.append({"p1": p1, "p2": p2, "P_h(c)": T.PH - 0.5 * math.log(c / T.A0)})
    rec = {"d": [float(x) for x in ds], "lams": {}}
    for lam in lams:
        rows = [KD.leading(lam, float(d), L) for d, L in zip(ds, lead)]
        walls = {}
        for name, sgn in (("d_minus", 1), ("d_plus", -1)):
            f = lambda d: math.cos(d) + sgn * 2 * lam * math.cos(2 * d)
            try:
                walls[name] = brentq(f, 1.0, math.pi / 2) if sgn == 1 else brentq(f, math.pi / 2, 2.2)
            except ValueError:
                walls[name] = None
        k = [r["kappa_D"] for r in rows]
        rec["lams"][str(lam)] = {"walls": walls, "kappa_D": k, "min_V0": [r["min_U_c_over_eps"] for r in rows]}
        inside = [kk for d, kk in zip(ds, k) if walls["d_minus"] and walls["d_plus"] and walls["d_minus"] + 0.005 < d < walls["d_plus"] - 0.005]
        print(json.dumps({"lam": lam, "walls": walls, "min_kappa_inside_walls_pm0.005": min(inside) if inside else None,
                          "kappa_at_pi2": float(np.interp(math.pi / 2, ds, k))}), flush=True)
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[2], [float(x) for x in sys.argv[3].split(",")], float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]))
