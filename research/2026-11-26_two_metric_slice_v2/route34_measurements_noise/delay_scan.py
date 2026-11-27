"""Wave 2: smallest two-metric gain over the delay on route 1's background (direct full grid, modes |k| <= K).

usage: python -B delay_scan.py EPS K n METHOD OUT_PREFIX [H]
  METHOD = DOP853 (rtol 1e-12, atol 1e-14, restarted at every output time) or GBS (fixed macro step H, 8 levels).
Delays: d/a in [0.1, 1.5] step 0.005, window [0.70, 0.90] step 0.0005, plus d/a = 0.7781173 and pi/8 (d = pi/4,
route 1's design delay) and pi/4 (d = pi/2); GBS uses the delays that are multiples of H.
Writes OUT_PREFIX.csv (one row per delay) and OUT_PREFIX.json (run record).
"""
import csv
import json
import math
import sys
import time

import numpy as np

from r1_tangent import R1Tangent, gains

A0 = 2.0


def delays(method, H):
    s = set()
    for i in range(0, 281):
        s.add(round(0.1 + 0.005 * i, 6))
    for i in range(0, 401):
        s.add(round(0.70 + 0.0005 * i, 6))
    if method == "DOP853":
        s.update({0.7781173, round(math.pi / 8, 9), round(math.pi / 4, 9)})
    da = sorted(s)
    d = [A0 * x for x in da]
    if method == "GBS":
        d = [x for x in d if abs(x / H - round(x / H)) < 1e-9]
    return d


def main(eps, K, n, method, prefix, H=None):
    t0 = time.time()
    prob = R1Tangent(eps, 0, K, n)
    ds = delays(method, H)
    times = [A0 + x for x in ds]
    rows_out = []
    rec = {"eps": eps, "K": K, "n": n, "method": method, "H": H, "inputs": prob.m, "delays": len(ds),
           "norms": "route 1, s = 0: velocity L2 (frame), orbit H^1, dlambda_theta in L2 unweighted; D adds "
                    "dlambda_theta(a) and dLambda(c)"}
    resK = np.arange(1, K + 1)
    for (c, y), d in zip(prob.integrate(times, method=method, H=H), ds):
        rows, tail = prob.observe(c, y)
        out = {"eps": eps, "K": K, "n": n, "method": method, "d": d, "d_over_a": d / A0}
        for cf in ("O", "A", "D"):
            s_adm, x = gains(prob, rows, cf, True, want_vector=(cf == "A"))
            out[f"gain_{cf}_adm"] = float(s_adm[0])
            out[f"gain2_{cf}_adm"] = float(s_adm[1])
            if cf == "A":
                w = np.abs(x) ** 2
                order = np.argsort(-w)[:3]
                out["A_minimizer_top"] = ";".join(f"{prob.labels[i][0]}{prob.labels[i][1]}:{w[i]:.3f}" for i in order)
                out["A_minimizer_Q_mass"] = float(sum(w[i] for i, l in enumerate(prob.labels) if l[0] == "Q"))
        for cf in ("A", "D"):
            s_unc, _ = gains(prob, rows, cf, False)
            out[f"gain_{cf}_unc"] = float(s_unc[0])
        if eps > 0:
            for cf in ("O", "A", "D"):
                out[f"gain_{cf}_adm_over_eps"] = out[f"gain_{cf}_adm"] / eps
        out["min_abs_sin_kd_k<=K"] = float(np.min(np.abs(np.sin(resK * d))))
        out["argmin_k_sin"] = int(resK[np.argmin(np.abs(np.sin(resK * d)))])
        out["fourier_tail_top4"] = tail
        rows_out.append(out)
    rec["nfev"] = prob.nfev
    rec["wall_s"] = time.time() - t0
    keys = list(rows_out[0].keys())
    with open(prefix + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows_out:
            wr.writerow(r)
    win = [r for r in rows_out if 0.70 - 1e-9 <= r["d_over_a"] <= 0.90 + 1e-9]
    beyond = [r for r in rows_out if r["d_over_a"] >= 0.7781173 - 1e-9]
    below = [r for r in rows_out if r["d_over_a"] < 0.7781173 - 1e-9]
    for name, sub in (("window_0.70_0.90", win), ("beyond_0.778", beyond), ("below_0.778", below)):
        rec[name] = {}
        for cf in ("O", "A", "D"):
            r = min(sub, key=lambda z: z[f"gain_{cf}_adm"])
            rec[name][cf] = {"min_gain_adm": r[f"gain_{cf}_adm"], "at_d_over_a": r["d_over_a"],
                             "min_gain_over_eps": r[f"gain_{cf}_adm"] / eps if eps > 0 else None,
                             "minimizer": r.get("A_minimizer_top") if cf == "A" else None}
    rec["max_fourier_tail"] = max(r["fourier_tail_top4"] for r in rows_out)
    json.dump(rec, open(prefix + ".json", "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("eps", "K", "n", "method", "delays", "wall_s", "max_fourier_tail")}),
          json.dumps(rec["beyond_0.778"]), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(float(a[1]), int(a[2]), int(a[3]), a[4], a[5], float(a[6]) if len(a) > 6 else None)
