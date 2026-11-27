"""Route S, wave C: the order-1 high-band floor without a weight commutator, by a pointwise form in (y, y').

In the order-1 norms ||Omega u||^2 = ||u||^2 + ||u'||^2 (u' = d/dth) for inputs and for every reading row. For a row
that is multiplication by f, (f y)' = f y' + f' y, so ||Omega M_f y||^2 = int |f y|^2 + |f y' + f' y|^2 is pointwise in
v = (y, y') in C^4; the twisted row rho0 = 2 sqrt(ac) p1 sin th (T h) gives, after th -> th + pi/2, the rows
(0, beta cos th, 0, 0) and (0, beta sin th, 0, -beta cos th), beta = sqrt(2ac) |p1(c)|. With the inputs written as
x = Omega y, ||x||^2 = int |v|^2, so for even inputs supported in |k| >= K1 and tau, tau' in (0, 1)
  ||Eff'^(1) x||^2 >= int v* [Q4(th) - eta_h (e_h e_h^T + e_h' e_h'^T) - eta_W I] v,
  Q4 = eps^2 (A0 + A1) + eps^2 (1 - tau)(B0 + B1) + eps^4 (1 - tau')(C0 + C1)   (outer products of the rows),
with the deviations of 10.2 weighted by <m>/<k> (e_rho1 = (1 + 1/K1) e_rho, e_W1 as in s_hiband1.py). Row A enters
exactly, so no tau_A split is needed. Positivity of Q4 - ... - s^2 I on interval theta cells by the interval LDL* test.
The pointwise form treats y' as independent of y, which can only lower the bound.

usage: python -B s_hiband1y.py OUT.json EPS K1 [K1 ...]
"""
import itertools
import json
import os
import sys
import time

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

A, C, E5 = HB.A, HB.C, HB.E5
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf
NC = 3000


def ldl_real(Mx):
    n = len(Mx)
    W = [[Mx[i][j] for j in range(n)] for i in range(n)]
    for k in range(n):
        d = W[k][k]
        if lo(d) <= 0:
            return False
        for i in range(k + 1, n):
            for j in range(k + 1, i + 1):
                W[i][j] = W[i][j] - W[i][k] * W[j][k] / d
                W[j][i] = W[i][j]
    return True


def cells_rows(k):
    out = []
    h = (iv.pi / 2) / NC
    for i in range(NC):
        th = iv.mpf([lo(h * i), hi(h * (i + 1))])
        cs, sn = iv.cos(th), iv.sin(th)
        c2, s2 = iv.cos(2 * th), iv.sin(2 * th)
        a = A
        ag, ah, agd, ahd = -2 * a * E5 * cs, 2 * a * sn, 2 * a * E5 * sn, 2 * a * cs
        b = k["betaB"]
        wg = 2 * a * (k["rhoP"] * sn ** 2 - E5 * cs ** 2)
        wh = 2 * a * k["kap"] * sn * cs
        wgd = 2 * a * (k["rhoP"] + E5) * s2
        whd = 2 * a * k["kap"] * c2
        z = iv.mpf(0)
        rows = {"A": [(ag, ah, z, z), (agd, ahd, ag, ah)], "B": [(z, b * cs, z, z), (z, b * sn, z, -b * cs)],
                "C": [(wg, wh, z, z), (wgd, whd, wg, wh)]}
        out.append(rows)
    return out


def outer_sum(rows):
    M = [[iv.mpf(0)] * 4 for _ in range(4)]
    for r in rows:
        for i in range(4):
            for j in range(4):
                M[i][j] = M[i][j] + r[i] * r[j]
    return M


def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def det4(m):
    tot = iv.mpf(0)
    for c in range(4):
        sub = [[m[r][cc] for cc in range(4) if cc != c] for r in range(1, 4)]
        term = m[0][c] * det3(sub)
        tot = tot + term if c % 2 == 0 else tot - term
    return tot


def lam_lower(rows):
    """lambda_min(R^T R) >= det / e3 for the 4 x 4 Gram matrix of the rows (Cauchy-Binet: sums of squares, so no
    cancellation): det = sum over 4-row subsets of det^2, e3 = sum over 3-column and 3-row subsets of det^2."""
    det = iv.mpf(0)
    for rs in itertools.combinations(range(len(rows)), 4):
        det = det + det4([rows[r] for r in rs]) ** 2
    e3 = iv.mpf(0)
    for cs in itertools.combinations(range(4), 3):
        for rs in itertools.combinations(range(len(rows)), 3):
            e3 = e3 + det3([[rows[r][c] for c in cs] for r in rs]) ** 2
    return det, e3


def floor_value(cells, eps_s, tau, taup, eta_h, eta_W):
    """lower bound of min over cells of lambda_min(Q4) - eta_h - eta_W (Weyl for the eta terms)"""
    e = iv.mpf(eps_s)
    e1, e2 = e, e ** 2
    t1, t2 = iv.sqrt(1 - iv.mpf(tau)), iv.sqrt(1 - iv.mpf(taup))
    best = None
    for rows in cells:
        R = [tuple(e1 * x for x in r) for r in rows["A"]] + [tuple(e1 * t1 * x for x in r) for r in rows["B"]] \
            + [tuple(e2 * t2 * x for x in r) for r in rows["C"]]
        det, e3 = lam_lower(R)
        lam = lo(det) / hi(e3) if hi(e3) > 0 else mpf(0)
        best = lam if best is None else min(best, lam)
    s2 = iv.mpf(best) - eta_h - eta_W
    return iv.sqrt(iv.mpf(lo(s2))) if lo(s2) > 0 else None


def main(out, eps_s, Ks):
    t0 = time.time()
    eps = float(eps_s)
    e = iv.mpf(eps_s)
    k = HB.constants()
    cells = cells_rows(k)
    rows = []
    for K1 in Ks:
        er = HB.errors(K1, k)
        Kk = iv.mpf(K1)
        erho1 = (1 + 1 / Kk) * er["e_rho"]
        eW1 = (2 * A * E5 + 2 * A * iv.sqrt(1 + E5 ** 2) / (Kk - 1)) * (1 + 1 / Kk) * er["dv"]
        erh, eWh = hi(erho1), hi(eW1)
        best = None
        for om in [float(x) for x in os.environ.get("S_HB1Y_OMS", "1e-2,1e-3,1e-4,1e-5").split(",")]:
            for taup in (0.1, 0.3, 0.5):
                tau = 1 - om
                eta_h = e ** 2 * (1 / iv.mpf(tau) - 1) * iv.mpf(erh) ** 2 / 2
                eta_W = e ** 4 * (1 / iv.mpf(taup) - 1) * iv.mpf(eWh) ** 2
                v = floor_value(cells[::20], eps_s, tau, taup, eta_h, eta_W)
                if v is not None and (best is None or lo(v) > best[0]):
                    best = (lo(v), tau, taup)
        row = {"K1": K1, "e_rho1_upper": upf(erho1), "e_W1_upper": upf(eW1)}
        if best is not None:
            _, tau, taup = best
            eta_h = e ** 2 * (1 / iv.mpf(tau) - 1) * iv.mpf(erh) ** 2 / 2
            eta_W = e ** 4 * (1 / iv.mpf(taup) - 1) * iv.mpf(eWh) ** 2
            v = floor_value(cells, eps_s, tau, taup, eta_h, eta_W)
            row.update({"tau": tau, "tau_prime": taup, "order1_floor_over_eps2_certified": dn(v / e ** 2) if v is not None else None})
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = {"eps": eps, "order_s": 1, "method": "pointwise (y, y') form, no commutator", "ncell": NC, "rows": rows,
           "wall_s": time.time() - t0, "label": "proved bound (interval cells, LDL* per cell) for even inputs supported in |k| >= K1"}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
