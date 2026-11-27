"""Wave 2: gains at a list of delays (resonances, the d = pi/2 neighbourhood, high-frequency carrier windows).

usage: python -B delay_points.py PLAN OUT_JSON
PLANS
  resonances : exact resonant delays in d in [0.2, 3.0] for k <= 8: k d in pi Z (dQ free wave), 2 k d in pi Z, and the
               eps = 0 Bessel nodes of dP (u_k(a+d) = 0); eps in {0, 1e-4, 3e-4}; K = 16 (n = 64) and K = 32 (n = 128).
  halfpi     : d = pi/2 + delta, delta in {0, +-1e-5, +-1e-4, +-1e-3, +-1e-2}; eps in {0, 3e-5, 1e-4, 3e-4, 1e-3};
               K = 16, 32, 64 (n = 4K); DOP853 and GBS (GBS: delta = 0 only, H = pi/2/400).
  halfpi128  : d = pi/2 and pi/2 - 1e-3 at K = 32, 64, 128 (n = 4K), eps 1e-4, 3e-4, with the minimizers' angular
               profile (mass near theta = +-pi/2, where the background tangent's transverse component cos(theta) vanishes).
  probes     : carriers kappa in {100, 300, 1000, 2000} (window |j| <= 6, n = 32) at the carrier's exact resonant
               delays d = m pi / kappa: all m in d in [1.4, 1.8] and about 40 m over [0.2, 3.0]; eps in {1e-4, 3e-4};
               d = pi/2 is resonant for every even carrier. GBS check at kappa = 1000.
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.special import j0, y0

from r1_tangent import R1Tangent, gains

A0 = 2.0


def bessel_nodes(k, dmax=3.0):
    from scipy.optimize import brentq
    u = lambda t: j0(k * A0) * y0(k * t) - y0(k * A0) * j0(k * t)
    ts = np.linspace(A0 + 1e-6, A0 + dmax, 6000)
    vals = u(ts)
    out = []
    for i in range(len(ts) - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            out.append(brentq(u, ts[i], ts[i + 1], xtol=1e-15) - A0)
    return out


def resonance_list():
    pts = {}
    for k in range(1, 9):
        for m in range(1, 40):
            d = m * math.pi / k
            if 0.2 <= d <= 3.0:
                pts.setdefault(round(d, 12), []).append(f"kd=m pi (k={k},m={m})")
            d2 = (2 * m - 1) * math.pi / (2 * k)
            if 0.2 <= d2 <= 3.0:
                pts.setdefault(round(d2, 12), []).append(f"2kd=odd pi (k={k})")
        for d in bessel_nodes(k):
            if 0.2 <= d <= 3.0:
                pts.setdefault(round(d, 12), []).append(f"dP Bessel node (k={k})")
    return dict(sorted(pts.items()))


def run_points(eps, kappa, J, n, ds, method="DOP853", H=None, rtol=1e-12, atol=1e-14, cfgs=("O", "A", "D")):
    prob = R1Tangent(eps, kappa, J, n)
    out = []
    t0 = time.time()
    for (c, y), d in zip(prob.integrate([A0 + x for x in ds], method=method, H=H, rtol=rtol, atol=atol), ds):
        rows, tail = prob.observe(c, y)
        rec = {"d": d, "d_over_a": d / A0, "tail": tail}
        for cf in cfgs:
            constrained = kappa == 0
            s, x = gains(prob, rows, cf, constrained, want_vector=True)
            w = np.abs(x) ** 2
            order = np.argsort(-w)[:3]
            rec[cf] = {"gain": float(s[0]), "gain2": float(s[1]),
                       "over_eps": float(s[0] / eps) if eps > 0 else None,
                       "over_eps2": float(s[0] / eps ** 2) if eps > 0 else None,
                       "top": [[prob.labels[i][0], int(prob.labels[i][1]), float(w[i])] for i in order]}
        out.append(rec)
    return out, {"nfev": prob.nfev, "wall_s": time.time() - t0}


def main(plan, path):
    res = {"plan": plan}
    t0 = time.time()
    if plan == "resonances":
        pts = resonance_list()
        ds = list(pts.keys())
        res["points"] = {str(d): v for d, v in pts.items()}
        for K, n in ((16, 64), (32, 128)):
            for eps in (0.0, 1e-4, 3e-4):
                rows, info = run_points(eps, 0, K, n, ds)
                res[f"K{K}_eps{eps}"] = {"rows": rows, **info}
                print(json.dumps({"K": K, "eps": eps, **info}), flush=True)
                json.dump(res, open(path, "w"), indent=1)
    elif plan == "halfpi":
        deltas = [-1e-2, -1e-3, -1e-4, -1e-5, 0.0, 1e-5, 1e-4, 1e-3, 1e-2]
        ds = [math.pi / 2 + x for x in deltas]
        for K, n in ((16, 64), (32, 128), (64, 256)):
            for eps in ((0.0, 3e-5, 1e-4, 3e-4, 1e-3) if K < 64 else (1e-4, 3e-4)):
                rows, info = run_points(eps, 0, K, n, ds)
                res[f"K{K}_eps{eps}"] = {"rows": rows, **info}
                print(json.dumps({"K": K, "eps": eps, "A_at_pi2": rows[4]["A"]["gain"], "D_at_pi2": rows[4]["D"]["gain"],
                                  **info}), flush=True)
                json.dump(res, open(path, "w"), indent=1)
        H = (math.pi / 2) / 400
        for eps in (1e-4, 3e-4):
            rows, info = run_points(eps, 0, 32, 128, [math.pi / 2], method="GBS", H=H)
            res[f"K32_eps{eps}_GBS"] = {"rows": rows, **info, "H": H}
            print(json.dumps({"GBS": True, "eps": eps, "A_at_pi2": rows[0]["A"]["gain"]}), flush=True)
            json.dump(res, open(path, "w"), indent=1)
    elif plan == "halfpi128":
        # Added after the K = 64 scan: D's gain at d = pi/2 fell ~1/K. Check K = 128 and the minimizers' spatial profile.
        th = np.linspace(-math.pi, math.pi, 2049)[:-1]
        only = os.environ.get("HALFPI128_ONLY")          # e.g. "128:0.0003" to rerun one case
        cases = [(K, n, eps) for K, n in ((32, 128), (64, 256), (128, 512)) for eps in (1e-4, 3e-4)]
        if only:
            Ko, eo = only.split(":")
            cases = [c for c in cases if c[0] == int(Ko) and c[2] == float(eo)]
            if os.path.exists(path):
                res.update(json.load(open(path)))
        for K, n, eps in cases:
            if True:
                prob = R1Tangent(eps, 0, K, n)
                ds = [math.pi / 2 - 1e-3, math.pi / 2]
                recs = []
                for (c, y), d in zip(prob.integrate([A0 + x for x in ds]), ds):
                    rows, tail = prob.observe(c, y)
                    rec = {"d": d, "tail": tail}
                    for cf in ("O", "A", "D"):
                        sv, x = gains(prob, rows, cf, True, want_vector=True)
                        fP = sum(x[i] * np.exp(1j * k * th) for i, (cc, k) in enumerate(prob.labels) if cc == "P")
                        fQ = sum(x[i] * np.exp(1j * k * th) for i, (cc, k) in enumerate(prob.labels) if cc == "Q")
                        dens = np.abs(fP) ** 2 + np.abs(fQ) ** 2
                        dens = dens / dens.sum()
                        near = lambda c0, r: float(dens[np.abs(np.angle(np.exp(1j * (th - c0)))) <= r].sum())
                        rec[cf] = {"gain": float(sv[0]), "gain2": float(sv[1]), "over_eps": float(sv[0] / eps),
                                   "Q_mass": float((np.abs(fQ) ** 2).sum() / (np.abs(fP) ** 2 + np.abs(fQ) ** 2).sum()),
                                   "mass_within_0.2_of_+-pi/2": near(math.pi / 2, 0.2) + near(-math.pi / 2, 0.2),
                                   "mass_within_0.2_of_0_pi": near(0.0, 0.2) + near(math.pi, 0.2),
                                   "uniform_reference_mass_0.2": 2 * 0.4 / (2 * math.pi)}
                    recs.append(rec)
                res[f"K{K}_eps{eps}"] = {"rows": recs, "nfev": prob.nfev}
                print(json.dumps({"K": K, "eps": eps, "A": recs[-1]["A"]["gain"], "D": recs[-1]["D"]["gain"],
                                  "D_conc": recs[-1]["D"]["mass_within_0.2_of_+-pi/2"]}), flush=True)
                json.dump(res, open(path, "w"), indent=1)
    elif plan == "pi":
        # Added: d = pi (d/a = pi/2 = 1.571, just beyond the scanned range), where every dQ mode is a free-wave kernel.
        ds = [math.pi - 1e-3, math.pi]
        for K, n in ((16, 64), (32, 128), (64, 256)):
            for eps in (1e-4, 3e-4):
                rows, info = run_points(eps, 0, K, n, ds)
                res[f"K{K}_eps{eps}"] = {"rows": rows, **info}
                print(json.dumps({"K": K, "eps": eps, "A_at_pi": rows[-1]["A"]["gain"], "D_at_pi": rows[-1]["D"]["gain"],
                                  **info}), flush=True)
                json.dump(res, open(path, "w"), indent=1)
    elif plan == "p1zero":
        # Added after the resonance table: the dP Bessel-node family's first-order lift in A goes through
        # P_theta(c) = -eps p1(c) sin(theta), p1 the k = 1 mode (p1(a) = 1, p1'(a) = 0), which vanishes at d_p1.
        from scipy.optimize import brentq
        from scipy.special import j1, y1
        M = np.array([[j0(A0), y0(A0)], [-j1(A0), -y1(A0)]])
        al, be = np.linalg.solve(M, [1.0, 0.0])
        p1 = lambda t: al * j0(t) + be * y0(t)
        d_p1 = brentq(lambda d: p1(A0 + d), 1.5, 1.9, xtol=1e-15)
        res["d_p1"] = d_p1
        res["d_p1_over_a"] = d_p1 / A0
        for kappa in (100, 300, 1000):
            u = lambda t: j0(kappa * A0) * y0(kappa * t) - y0(kappa * A0) * j0(kappa * t)
            ts = np.linspace(A0 + d_p1 - 4 * math.pi / kappa, A0 + d_p1 + 4 * math.pi / kappa, 4001)
            vals = u(ts)
            nodes = [brentq(u, ts[i], ts[i + 1], xtol=1e-15) - A0 for i in range(len(ts) - 1) if vals[i] * vals[i + 1] < 0]
            nodes = sorted(nodes, key=lambda x: abs(x - d_p1))[:3]
            far = [m * math.pi / kappa for m in (int(1.2 * kappa / math.pi), int(2.6 * kappa / math.pi))]
            ds = sorted(nodes + far)
            for eps in (1e-4, 3e-4):
                rows, info = run_points(eps, kappa, 6, 32, ds, rtol=1e-11, atol=1e-13, cfgs=("A", "D"))
                for r in rows:
                    r["p1_at_c"] = float(p1(A0 + r["d"]))
                    r["is_dP_node"] = any(abs(r["d"] - x) < 1e-12 for x in nodes)
                res[f"kappa{kappa}_eps{eps}"] = {"rows": rows, **info}
                print(json.dumps({"kappa": kappa, "eps": eps, "d_p1": d_p1,
                                  "rows": [(round(r["d"] / A0, 6), r["is_dP_node"], "%.3e" % (r["A"]["gain"] / eps),
                                            r["A"]["top"][0][0], "%.3f" % r["p1_at_c"]) for r in rows]}), flush=True)
                json.dump(res, open(path, "w"), indent=1)
    elif plan == "probes":
        for kappa in (100, 300, 1000, 2000):
            ms = sorted(set([m for m in range(1, int(3.0 * kappa / math.pi) + 1)
                             if 1.4 <= m * math.pi / kappa <= 1.8 and (kappa <= 300 or m % max(1, kappa // 300) == 0)]
                            + [m for m in range(1, int(3.0 * kappa / math.pi) + 1)
                               if m % max(1, int(kappa / 13)) == 0 and m * math.pi / kappa >= 0.2]
                            + ([kappa // 2] if kappa % 2 == 0 else [])))
            ds = [m * math.pi / kappa for m in ms if 0.2 <= m * math.pi / kappa <= 3.0]
            for eps in (1e-4, 3e-4):
                rows, info = run_points(eps, kappa, 6, 32, ds, rtol=1e-11, atol=1e-13, cfgs=("A", "D"))
                res[f"kappa{kappa}_eps{eps}"] = {"rows": rows, **info}
                print(json.dumps({"kappa": kappa, "eps": eps, "points": len(ds), **info}), flush=True)
                json.dump(res, open(path, "w"), indent=1)
        kappa = 1000
        H = math.pi / kappa / 4
        ds = [m * math.pi / kappa for m in (450, 480, 500, 520, 550)]
        rows, info = run_points(1e-4, kappa, 6, 32, ds, method="GBS", H=H, cfgs=("A", "D"))
        res["kappa1000_eps0.0001_GBS"] = {"rows": rows, **info, "H": H}
        json.dump(res, open(path, "w"), indent=1)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
