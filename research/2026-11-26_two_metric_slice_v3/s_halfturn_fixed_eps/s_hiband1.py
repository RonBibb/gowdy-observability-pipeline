"""Route S, order-1 check: the pointwise high-band floor of Eff' in T1-type order-1 norms (H^1 inputs; H^2 OP, OQ;
H^1 Rc, Ra), i.e. of Omega Eff' Omega^{-1} with Omega = <k> mode by mode, for even inputs supported in |k| >= K0.

Omega X Omega^{-1} = X + [Omega, X] Omega^{-1}; for |k| >= K0 the commutators are bounded by Schur's test with
|<m>/<k> - 1| <= |m - k| / K0:
  Row A (eps Ra1):  ||[Omega, Ra1] Omega^{-1}|| <= c_A = 2a sqrt(1 + e^{2/5}) / K0,
  Row B (h only):   e_rho1 = (1 + 1/K0) e_rho(K0) + 2 sqrt(ac) |p1(c)| / K0,
  Row C:            e_W1 = (2a e^{1/5} + c_A') (1 + 1/K0) dv(K0) + 2a sqrt((rho_P + e^{1/5})^2 + kappa^2) / K0,
with c_A' = 2a sqrt(1 + e^{2/5}) / (K0 - 1) and e_rho, dv the order-zero bounds of s_hiband.py at K0. Then, for
tau_A, tau, tau' in (0, 1),
  ||Omega Eff' Omega^{-1} x||^2 >= inf_th lambda_min(Q(th) - eta_h e_h e_h^T) - eta_W - eta_A,
  Q = eps^2((1 - tau_A) a_A a_A^T + (1 - tau) b_B b_B^T) + eps^4 (1 - tau') w w^T,
  eta_A = eps^2 (1/tau_A - 1) c_A^2, eta_h = eps^2 (1/tau - 1) e_rho1^2 / 2, eta_W = eps^4 (1/tau' - 1) e_W1^2.
(Row B: ||Omega P-perp R1pq x||^2 >= 1/2 ||Omega rho Omega^{-1} h||^2, the weights being the same on the OP and Rc rows
of one mode.) Constants and theta cells from s_hiband.py (interval arithmetic, outward rounding).

Order s >= 1 (wave C): the weight ratio becomes (<m>/<k>)^s, so 1/K0 and 2/K0 above are replaced by
d1 = (1 + 1/K0)^s - 1 and d2 = (1 + 2/K0)^s - 1, and the factors (1 + 1/K0) by (1 + 1/K0)^s (S_ORDER environment
variable, default 1).

usage: python -B s_hiband1.py OUT.json EPS K0 [K0 ...]
"""
import json
import os
import sys
import time

import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
from mpmath import iv  # noqa: E402

A, C, E5 = HB.A, HB.C, HB.E5
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf


def floor_float(arr, eps, tA, tau, taup, eta_h, eta_rest):
    a1, t1, t2 = 1 - tA, 1 - tau, 1 - taup
    det = eps ** 4 * a1 * t1 * arr["AB2"][0] + eps ** 6 * a1 * t2 * arr["AW2"][0] + eps ** 6 * t1 * t2 * arr["BW2"][0]
    qgg = eps ** 2 * a1 * arr["ag2"][1] + eps ** 4 * t2 * arr["wg2"][1]
    tr = eps ** 2 * a1 * arr["aa2"][1] + eps ** 2 * t1 * arr["bh2"][1] + eps ** 4 * t2 * arr["ww2"][1]
    num = det - eta_h * qgg
    if num.min() <= 0:
        return -1.0
    return float((num / tr).min() - eta_rest)


def floor_rig(cells, eps_s, tA, tau, taup, eta_h, eta_rest):
    e = iv.mpf(eps_s)
    e2, e4, e6 = e ** 2, e ** 4, e ** 6
    a1, t1, t2 = 1 - iv.mpf(tA), 1 - iv.mpf(tau), 1 - iv.mpf(taup)
    lam = None
    for q in cells:
        det = e4 * a1 * t1 * q["AB2"] + e6 * a1 * t2 * q["AW2"] + e6 * t1 * t2 * q["BW2"]
        qgg = e2 * a1 * q["ag2"] + e4 * t2 * q["wg2"]
        tr = e2 * a1 * q["aa2"] + e2 * t1 * q["bh2"] + e4 * t2 * q["ww2"]
        num = det - eta_h * qgg
        if lo(num) <= 0:
            return None
        v = lo(num / tr)
        lam = v if lam is None else min(lam, v)
    s2 = iv.mpf(lam) - eta_rest
    return iv.sqrt(iv.mpf(lo(s2))) if lo(s2) > 0 else None


def main(out, eps_s, Ks):
    t0 = time.time()
    eps = float(eps_s)
    e = iv.mpf(eps_s)
    k = HB.constants()
    cells, arr = HB.cell_data(k)
    sq = iv.sqrt(1 + E5 ** 2)
    so = int(os.environ.get("S_ORDER", "1"))
    rows = []
    for K0 in Ks:
        er = HB.errors(K0, k)
        Kk = iv.mpf(K0)
        d1 = (1 + 1 / Kk) ** so - 1
        d1m = (1 + 1 / (Kk - 1)) ** so - 1
        d2 = (1 + 2 / Kk) ** so - 1
        g1 = (1 + 1 / Kk) ** so
        cA = 2 * A * sq * d1
        cA1 = 2 * A * sq * d1m
        erho1 = g1 * er["e_rho"] + 2 * iv.sqrt(A * C) * abs(k["p1c"]) * d1
        eW1 = (2 * A * E5 + cA1) * g1 * er["dv"] + A * d2 * iv.sqrt((k["rhoP"] + E5) ** 2 + k["kap"] ** 2)
        cAh, erh, eWh = float(hi(cA)), float(hi(erho1)), float(hi(eW1))
        best = (-1.0, None)
        for om_A in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            for om in (1e-1, 1e-2, 1e-3, 5e-4, 1e-4, 1e-5):
                for taup in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
                    tA, tau = 1 - om_A, 1 - om
                    eta_h = eps ** 2 * (1 / tau - 1) * erh ** 2 / 2
                    eta_rest = eps ** 4 * (1 / taup - 1) * eWh ** 2 + eps ** 2 * (1 / tA - 1) * cAh ** 2
                    v = floor_float(arr, eps, tA, tau, taup, eta_h, eta_rest)
                    if v > best[0]:
                        best = (v, (tA, tau, taup))
        row = {"K0": K0, "c_A_upper": upf(cA), "e_rho1_upper": upf(erho1), "e_W1_upper": upf(eW1)}
        if best[1] is not None:
            tA, tau, taup = best[1]
            eta_h = e ** 2 * (1 / iv.mpf(tau) - 1) * iv.mpf(erh) ** 2 / 2
            eta_rest = e ** 4 * (1 / iv.mpf(taup) - 1) * iv.mpf(eWh) ** 2 + e ** 2 * (1 / iv.mpf(tA) - 1) * iv.mpf(cAh) ** 2
            ref = floor_rig(cells, eps_s, tA, tau, taup, eta_h, eta_rest)
            row.update({"tau_A": tA, "tau": tau, "tau_prime": taup,
                        "order1_floor_over_eps2": dn(ref / e ** 2) if ref is not None else None})
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = {"eps": eps, "order_s": so, "rows": rows, "wall_s": time.time() - t0,
           "label": "proved bound (interval arithmetic) for even inputs supported in |k| >= K0, order-1 weights; see docstring"}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
