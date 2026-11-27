"""Route S, wave B: a rigorous floor of the first-order effective operator Eff' on the high band of even inputs, and the
full-map floor it gives through the parity elimination of DERIVATION_S.md section 8 (derivation: section 10).

Leading symbol, an exact multiplication operator on x(th) = (g, h)(th) (g the Q input, h the P input, d = pi/2):
  Row A (order eps, exact for every k):  a_A = 2a(-e^{1/5} cos th, sin th)  (the explicit initial momentum density);
  Row B (order eps, P-perp R1pq, h only): ||Row B x||^2 >= 1/2 ||rho||^2, rho the first-order Rc of the P input, with
      leading symbol b_B = (0, sqrt(2ac) p1(c) cos th) (after th -> th + pi/2, which the norm does not see);
  Row C (order eps^2, W = Ra2 - Ra1 R0+ R1pq): w = (2a(rho_P sin^2 th - e^{1/5} cos^2 th), 2a kappa sin th cos th),
      rho_P = 2 e^{1/5} I / sqrt(a), kappa = c p1(c) + e^{2/5} sqrt(a) I, I = int_0^{pi/2} sin 2s / sqrt(a + s) ds.
Per-entry errors for even |k| >= K are explicit (Liouville-Green with Gronwall, mu = 1/4, one integration by parts with
the exact boundary terms of the fast phases) and are assembled by Schur's test into ||delta rho|| <= e_rho(K) ||h|| and
||W - W0|| <= e_W(K).
Refined floor, pointwise in th: for x supported in |k| >= K and tau, tau' in (0, 1),
  ||Eff' x||^2 >= int x* [Q(th) - eta_h e_h e_h^T] x - eta_W ||x||^2,
  Q = eps^2 (a_A a_A^T + (1 - tau) b_B b_B^T) + eps^4 (1 - tau') w w^T, eta_h = eps^2 (1/tau - 1) e_rho^2 / 2,
  eta_W = eps^4 (1/tau' - 1) e_W^2, with lambda_min >= det / tr on interval th cells (det by Cauchy-Binet).
Constants in interval arithmetic (mpmath.iv): I by the midpoint rule with a second-derivative remainder; p1(c), p1'(c)
and the variations of p1, p1' from the referee's validated Taylor steps (ref_homog_cell.P1, imported read-only).

usage: python -B s_hiband.py bound OUT.json EPS K1 [K1 ...]
       python -B s_hiband.py check OUT.json NPZ                    (entry bounds against 6B's complex-basis R0, R1)
       python -B s_hiband.py numfloor OUT.json NPZ EPS K1 [K1 ...]  (actual Eff' on K1 <= |k| <= K, and operator errors)
       python -B s_hiband.py hybrid OUT.json NPZ BOUND.json K1      (the remaining inequality RI of section 10.5 on the
                                                                     finite band, in floating point: exact low modes)
       python -B s_hiband.py upcheck OUT.json NPZ BOUND.json         (the uncertainty-principle sufficient condition of
                                                                     section 10.5, floating point, 6B's low-mode entries)
"""
import json
import math
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parents[2] / "2026-11-26_two_metric_slice_v2"
sys.path.insert(0, str(V2 / "referee_route1" / "two_ended"))
import ref_homog_cell as RC  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

A = iv.mpf(2)
C = 2 + iv.pi / 2
D = iv.pi / 2
MU = iv.mpf(1) / 4
DL = 1 / A - 1 / C
E5 = iv.exp(iv.mpf(1) / 5)
SA_M = {"3e-4": 997.6128, "1e-4": 994.8116}  # S-a order-zero M_upper (s_a_bound.json), rounded up
RHO2 = 143.44738  # ||R2|| upper bound, order zero (s_a_bound.json, R2_norm_upper 143.44737...), rounded up
GAMMA = 0.7483977  # odd gap lower bound (evidence/odd_gap.json, 0.74839772...), rounded down


def lo(x):
    return mpf(x.a)


def hi(x):
    return mpf(x.b)


def fl(x):
    return float(mpf(x.mid))


def dn(x):
    """float rounded down from an interval's lower end (or an mpf)."""
    v = mpf(x.a) if hasattr(x, "a") else mpf(x)
    f = float(v)
    return math.nextafter(f, -math.inf) if mpf(f) > v else f


def upf(x):
    """float rounded up from an interval's upper end (or an mpf)."""
    v = mpf(x.b) if hasattr(x, "b") else mpf(x)
    f = float(v)
    return math.nextafter(f, math.inf) if mpf(f) < v else f


def integral_I(N=4000):
    h = D / N
    h3 = hi(h ** 3 / 24)
    tot = iv.mpf(0)
    for i in range(N):
        cell = iv.mpf([lo(h * i), hi(h * (i + 1))])
        mid = h * (2 * i + 1) / 2
        fm = iv.sin(2 * mid) / iv.sqrt(A + mid)
        r = 1 / iv.sqrt(A + cell)
        s2, c2 = iv.sin(2 * cell), iv.cos(2 * cell)
        f2 = -4 * s2 * r - 2 * c2 * r ** 3 + s2 * 3 * r ** 5 / 4
        e = h3 * hi(abs(f2))
        tot = tot + h * fm + iv.mpf([-e, e])
    return tot


def p1_constants(nsub=64):
    cl = Fr(357079632679, 10 ** 11)
    ch = cl + Fr(1, 10 ** 11)
    assert lo(C) > lo(RC.I(cl)) and hi(C) < hi(RC.I(ch))
    P = RC.P1(ch)
    p1c, p1dc = P.on(cl, ch)
    var1, var2 = iv.mpf(0), iv.mpf(0)
    for b, h, *_ in P.steps:
        for j in range(nsub):
            tlo, thi = b + h * j / nsub, b + h * (j + 1) / nsub
            v, dv = P.on(tlo, thi)
            t = iv.mpf([lo(RC.I(tlo)), hi(RC.I(thi))])
            w = RC.I(thi - tlo)
            var1 = var1 + w * hi(abs(dv))
            var2 = var2 + w * hi(abs(-dv / t - v))
    return p1c, p1dc, var1, var2


def constants():
    I_ = integral_I()
    p1c, p1dc, var1, var2 = p1_constants()
    sA, sC = iv.sqrt(A), iv.sqrt(C)
    c0 = E5 * I_ / sA
    k = dict(I=I_, p1c=p1c, p1dc=p1dc, var_p1=var1, var_p1d=var2, c0=c0, rhoP=2 * c0,
             kap=C * p1c + E5 ** 2 * sA * I_, betaB=iv.sqrt(2 * A * C) * abs(p1c),
             J2=2 / sA - 4 / sC + 2 * sA / C,
             Z1c=2 * MU * sA * (2 * (sC - sA) / A - 2 * (1 / sA - 1 / sC)) + (1 - iv.sqrt(A / C)),
             Vp1=1 + abs(p1c) + var1, Vp1d=abs(p1dc) + var2)
    k["v0norm"] = iv.sqrt(iv.mpf(max(hi(k["rhoP"] ** 2 + E5 ** 2 * A * I_ ** 2), hi((C * p1c) ** 2))))
    k["two_a_rhoP"] = 2 * A * k["rhoP"]
    return k


def errors(K, k):
    """Upper bounds (intervals; use hi) for the complement |k| >= K (K even >= 2), m = k +- 1, |m| >= K - 1."""
    Kk, Km = iv.mpf(K), iv.mpf(K - 1)
    BK, BM = iv.exp(MU * DL / Kk), iv.exp(MU * DL / Km)
    sac = iv.sqrt(A / C)
    p1, p1d = abs(k["p1c"]), abs(k["p1dc"])
    lgk = MU * DL * BK * (p1d / Kk + p1 * (1 / Kk + 1 / (2 * C * Kk ** 2)))
    e_rho = 2 * C * sac * lgk
    th = MU * DL * BM / Km
    r_u = ((1 / iv.sqrt(A) - 1 / iv.sqrt(C)) / Kk + 2 * MU * BM * k["J2"] / Km) / k["I"]
    e_Pg = k["c0"] * (r_u + th) / (1 - th)
    r_rho = lgk / p1
    n = 1 / (1 + 2 * Km ** 2)
    e_Ph = (C * p1 / 2) * (r_rho + n + th + r_rho * n) / (1 - th)
    e_Qg = (abs(1 + k["p1dc"]) + k["var_p1"] + k["var_p1d"]) / (2 * (2 * Kk - 1))
    e_Qh = E5 * ((1 - iv.sqrt(A / C)) / 2 + BK * k["Z1c"]) / Kk
    blocks = dict(Pg=2 * e_Pg, Ph=2 * e_Ph, Qg=2 * e_Qg, Qh=2 * e_Qh)
    dv = iv.sqrt(sum(b ** 2 for b in blocks.values()))
    return dict(e_rho=e_rho, entry=dict(Pg=e_Pg, Ph=e_Ph, Qg=e_Qg, Qh=e_Qh), block=blocks, dv=dv, e_W=2 * A * E5 * dv)


def cell_data(k, N=3000):
    cells = []
    h = D / N
    for i in range(N):
        th = iv.mpf([lo(h * i), hi(h * (i + 1))])
        cs, sn = iv.cos(th), iv.sin(th)
        ag, ah = -2 * A * E5 * cs, 2 * A * sn
        bh = k["betaB"] * cs
        wg = 2 * A * (k["rhoP"] * sn ** 2 - E5 * cs ** 2)
        wh = 2 * A * k["kap"] * sn * cs
        AB, AW, BW = ag * bh, ag * wh - ah * wg, bh * wg
        cells.append(dict(AB2=AB ** 2, AW2=AW ** 2, BW2=BW ** 2, ag2=ag ** 2, wg2=wg ** 2, aa2=ag ** 2 + ah ** 2,
                          bh2=bh ** 2, ww2=wg ** 2 + wh ** 2))
    arr = {key: (np.array([float(lo(c[key])) for c in cells]), np.array([float(hi(c[key])) for c in cells]))
           for key in cells[0]}
    return cells, arr


def floor_float(arr, eps, tau, taup, eta_h, eta_W):
    t1, t2 = 1 - tau, 1 - taup
    det = eps ** 4 * t1 * arr["AB2"][0] + eps ** 6 * t2 * arr["AW2"][0] + eps ** 6 * t1 * t2 * arr["BW2"][0]
    qgg = eps ** 2 * arr["ag2"][1] + eps ** 4 * t2 * arr["wg2"][1]
    tr = eps ** 2 * arr["aa2"][1] + eps ** 2 * t1 * arr["bh2"][1] + eps ** 4 * t2 * arr["ww2"][1]
    num = det - eta_h * qgg
    if num.min() <= 0:
        return -1.0
    return float((num / tr).min() - eta_W)


def floor_rig(cells, eps, tau, taup, eta_h, eta_W):
    e = iv.mpf(eps)
    e2, e4, e6 = e ** 2, e ** 4, e ** 6
    t1, t2 = 1 - iv.mpf(tau), 1 - iv.mpf(taup)
    lam = None
    for q in cells:
        det = e4 * t1 * q["AB2"] + e6 * t2 * q["AW2"] + e6 * t1 * t2 * q["BW2"]
        qgg = e2 * q["ag2"] + e4 * t2 * q["wg2"]
        tr = e2 * q["aa2"] + e2 * t1 * q["bh2"] + e4 * t2 * q["ww2"]
        num = det - eta_h * qgg
        if lo(num) <= 0:
            return None
        v = lo(num / tr)
        lam = v if lam is None else min(lam, v)
    s2 = iv.mpf(lam) - eta_W
    return iv.sqrt(iv.mpf(lo(s2))) if lo(s2) > 0 else None


def glue(sig, vnorm, eps):
    """Parity elimination (DERIVATION section 8, item 4): lower bound of sigma_min(Pi_S E) on {x : x_e in H}."""
    e = iv.mpf(eps)
    rho2, gam, ra = iv.mpf(RHO2), iv.mpf(GAMMA), 2 * A * E5
    den = 1 - e ** 2 * rho2 / gam
    kap_o, lam_o, beta = e * vnorm / den, (1 / gam) / den, e * ra / gam
    C2 = rho2 + ra + beta * rho2
    A1 = 1 + beta + e ** 2 * C2 * lam_o
    sp = sig - e ** 2 * C2 * kap_o
    return sp / ((1 + kap_o) * A1 + sp * lam_o), dict(kappa_o=upf(kap_o), lambda_o=upf(lam_o), beta=upf(beta), C2=upf(C2),
                                                      loss_over_eps2=upf(C2 * kap_o))


def bound(out, eps_s, Ks):
    t0 = time.time()
    eps = float(eps_s)
    k = constants()
    cells, arr = cell_data(k)
    s_inf2 = floor_rig(cells, eps_s, 0, 0, iv.mpf(0), iv.mpf(0))
    taus = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999, 0.99999]
    tauws = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rows = []
    e = iv.mpf(eps_s)
    for K in Ks:
        er = errors(K, k)
        erh, eWh = hi(er["e_rho"]), hi(er["e_W"])
        weyl = s_inf2 - iv.sqrt(e ** 2 * iv.mpf(erh) ** 2 / 2 + e ** 4 * iv.mpf(eWh) ** 2) if s_inf2 is not None else None
        best = (-1.0, None, None)
        for tau in taus:
            for taup in tauws:
                eta_h = eps ** 2 * (1 / tau - 1) * float(erh) ** 2 / 2
                eta_W = eps ** 4 * (1 / taup - 1) * float(eWh) ** 2
                v = floor_float(arr, eps, tau, taup, eta_h, eta_W)
                if v > best[0]:
                    best = (v, tau, taup)
        ref = None
        if best[1] is not None:
            tau, taup = best[1], best[2]
            eta_h = e ** 2 * (1 / iv.mpf(tau) - 1) * iv.mpf(erh) ** 2 / 2
            eta_W = e ** 4 * (1 / iv.mpf(taup) - 1) * iv.mpf(eWh) ** 2
            ref = floor_rig(cells, eps_s, tau, taup, eta_h, eta_W)
        sig = max([s for s in (weyl, ref) if s is not None and lo(s) > 0], key=lambda s: lo(s), default=None)
        vnorm = k["v0norm"] + er["dv"]
        row = {"K1": K, "e_rho_upper": upf(erh), "e_W_upper": upf(eWh), "dv_upper": upf(er["dv"]),
               "entry_upper": {b: upf(x) for b, x in er["entry"].items()},
               "weyl_floor_over_eps2": dn(weyl / e ** 2) if weyl is not None and lo(weyl) > 0 else None,
               "refined_tau": best[1], "refined_tau_prime": best[2],
               "refined_floor_over_eps2": dn(ref / e ** 2) if ref is not None else None,
               "v_norm_upper_on_band": upf(vnorm)}
        if sig is not None:
            sg, gl = glue(iv.mpf(lo(sig)), iv.mpf(hi(vnorm)), eps_s)
            fullf = iv.mpf(lo(sg)) - iv.mpf(SA_M[eps_s]) * e ** 3
            row.update({"sigma_eff_over_eps2": dn(iv.mpf(lo(sig)) / e ** 2), "glue": gl,
                        "sigma_subset_over_eps2": dn(iv.mpf(lo(sg)) / e ** 2),
                        "full_map_floor_over_eps2": dn(fullf / e ** 2)})
        rows.append(row)
        print(json.dumps(row), flush=True)
    # float cross-check of the symbol infimum on a fine grid (not part of the proof)
    th = np.linspace(0, math.pi / 2, 200001)
    a, e5 = 2.0, math.exp(0.2)
    rP, kp, bB = fl(k["rhoP"]), fl(k["kap"]), fl(k["betaB"])
    cs, sn = np.cos(th), np.sin(th)
    rA = np.stack([-2 * a * e5 * cs, 2 * a * sn], 1) * eps
    rB = np.stack([0 * cs, bB * cs], 1) * eps
    rW = np.stack([2 * a * (rP * sn ** 2 - e5 * cs ** 2), 2 * a * kp * sn * cs], 1) * eps ** 2
    Qm = np.einsum("ni,nj->nij", rA, rA) + np.einsum("ni,nj->nij", rB, rB) + np.einsum("ni,nj->nij", rW, rW)
    lam = np.linalg.eigvalsh(Qm)[:, 0]
    res = {"eps": eps, "constants": {n: [dn(x), upf(x)] for n, x in k.items()},
           "s_inf_symbol_lower_over_eps2": dn(s_inf2 / e ** 2),
           "s_inf_symbol_float_grid_over_eps2": float(np.sqrt(lam.min()) / eps ** 2),
           "argmin_theta_float": float(th[lam.argmin()]), "two_a_rhoP": [dn(k["two_a_rhoP"]), upf(k["two_a_rhoP"])],
           "S_a_M": SA_M[eps_s], "rho2": RHO2, "gamma": GAMMA, "rounding": "lower bounds rounded down, upper bounds up",
           "rows": rows, "wall_s": time.time() - t0,
           "doc": __doc__.split("\n\n")[0]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({x: y for x, y in res.items() if x not in ("rows", "constants")}))


def float_consts():
    k = constants()
    return {n: fl(x) for n, x in k.items()} | {"p1c_hi": float(hi(abs(k["p1c"]))), "p1dc_hi": float(hi(abs(k["p1dc"])))}


def entry_bounds(kk, m, F):
    a, c = 2.0, 2 + math.pi / 2
    mu, dl = 0.25, 0.5 - 1 / c
    ak, am = abs(kk), abs(m)
    BK, BM = math.exp(mu * dl / ak), math.exp(mu * dl / am)
    p1, p1d = F["p1c_hi"], F["p1dc_hi"]
    lgk = mu * dl * BK * (p1d / ak + p1 * (1 / ak + 1 / (2 * c * ak ** 2)))
    th = mu * dl * BM / am
    r_u = ((1 / math.sqrt(a) - 1 / math.sqrt(c)) / ak + 2 * mu * BM * F["J2"] / am) / F["I"]
    r_rho = lgk / abs(F["p1c"])
    n = 1 / (1 + 2 * m * m)
    return dict(rho=c * math.sqrt(a / c) * lgk, Pg=F["c0"] * (r_u + th) / (1 - th),
                Ph=(c * abs(F["p1c"]) / 2) * (r_rho + n + th + r_rho * n) / (1 - th),
                Qg=(abs(1 + F["p1dc"]) + F["var_p1"] + F["var_p1d"]) / (2 * (am + ak)),
                Qh=math.exp(0.2) * ((1 - math.sqrt(a / c)) / 2 + BK * F["Z1c"]) / ak)


def check(out, npz):
    t0 = time.time()
    F = float_consts()
    z = np.load(npz)
    K, M = int(z["K"]), int(z["M"])
    nm = 2 * M + 1
    R0, R1 = z["R0"], z["R1"]
    a, c = 2.0, 2 + math.pi / 2
    e5 = math.exp(0.2)
    colP = lambda q: q + K
    colQ = lambda q: 2 * K + 1 + q + K
    rOP, rOQ, rRc = (lambda q: q + M), (lambda q: nm + q + M), (lambda q: 2 * nm + q + M)
    stats = {t: {"max_ratio": 0.0, "at_k": None} for t in ("rho", "Pg", "Ph", "Qg", "Qh")}
    samples, perp_Q, op_P = [], 0.0, 0.0
    for kk in range(-(K - 2), K - 1, 2):
        if abs(kk) < 2:
            continue
        sk = (-1) ** (abs(kk) // 2)
        for sg in (1, -1):
            m = kk + sg
            br = math.sqrt(1 + m * m)
            um = R0[rOP(m), colP(m)] / br
            gQ = R0[rOQ(m), colQ(m)]
            u1 = R1[rOP(m), colQ(kk)] / br
            rc_q = R1[rRc(m), colQ(kk)]
            perp_Q = max(perp_Q, abs(rc_q - 1j * m * u1) / max(abs(rc_q), 1e-300))
            vPg = u1 / um
            OPp, Rcp = R1[rOP(m), colP(kk)], R1[rRc(m), colP(kk)]
            op_P = max(op_P, abs(OPp))
            vPh = (br * OPp - 1j * m * Rcp) / ((1 + 2 * m * m) * um)
            vQg = R1[rOQ(m), colQ(kk)] / gQ
            vQh = R1[rOQ(m), colP(kk)] / gQ
            rho0 = -sg * 1j * math.sqrt(a * c) * F["p1c"] * sk
            err = dict(rho=abs(Rcp - rho0), Pg=abs(vPg - sg * 1j * F["c0"]), Ph=abs(vPh + c * F["p1c"] / 2), Qg=abs(vQg),
                       Qh=abs(vQh + sg * 1j * e5 * math.sqrt(a) * F["I"] / 2))
            bnd = entry_bounds(kk, m, F)
            for t in stats:
                r = err[t] / bnd[t]
                if r > stats[t]["max_ratio"]:
                    stats[t] = {"max_ratio": float(r), "at_k": kk, "at_m": m, "err": float(err[t]), "bound": float(bnd[t])}
            if abs(kk) in (2, 4, 10, 32, 100, 256, 1000) and sg == 1:
                samples.append({"k": kk, "m": m, "err": {t: float(v) for t, v in err.items()},
                                "bound": {t: float(v) for t, v in bnd.items()}})
    res = {"npz": npz, "K": K, "stats": stats, "max_rel_Rc_minus_i_m_u1_Q_inputs": float(perp_Q),
           "max_OP_of_P_inputs": float(op_P), "samples": samples, "constants_float": F, "wall_s": time.time() - t0,
           "label": "numerical check of the proved per-entry bounds against 6B's computed first-order matrix (rtol of 6B)"}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({x: y for x, y in res.items() if x not in ("samples", "constants_float")}))


def numfloor(out, npz, eps_s, Ks):
    t0 = time.time()
    eps = float(eps_s)
    F = float_consts()
    z = np.load(npz)
    K, M = int(z["K"]), int(z["M"])
    nm = 2 * M + 1
    nrow = 4 * nm + 1
    rowm = np.zeros(nrow, int)
    chan = np.empty(nrow, dtype=object)
    for co, name in enumerate(("OP", "OQ", "Rc")):
        rowm[co * nm:(co + 1) * nm] = np.arange(-M, M + 1)
        chan[co * nm:(co + 1) * nm] = name
    chan[3 * nm] = "Lc"
    rowm[3 * nm + 1:] = np.arange(-M, M + 1)
    chan[3 * nm + 1:] = "Ra"
    colk = np.concatenate([np.arange(-K, K + 1), np.arange(-K, K + 1)])
    colc = np.array(["P"] * (2 * K + 1) + ["Q"] * (2 * K + 1))
    odd_r = (rowm % 2 == 1) & (chan != "Lc")
    ev_r = (rowm % 2 == 0) & (chan != "Lc")
    r_pq = odd_r & np.isin(chan, ["OP", "Rc", "OQ"])
    r_rao, r_rae = odd_r & (chan == "Ra"), ev_r & (chan == "Ra")
    cod, cev = colk % 2 == 1, colk % 2 == 0
    R0 = z["R0"][np.ix_(r_pq, cod)]
    nrm2 = np.sum(np.abs(R0) ** 2, axis=0)
    R0p = R0.conj().T / nrm2[:, None]
    gram_off = float(np.abs(R0.conj().T @ R0 - np.diag(nrm2)).max())
    R1 = z["R1"]
    R1pq, Ra1_oe, Ra1_eo = R1[np.ix_(r_pq, cev)], R1[np.ix_(r_rao, cev)], R1[np.ix_(r_rae, cod)]
    del R1
    Ra2_ee = z["R2"][np.ix_(r_rae, cev)]
    v = R0p @ R1pq
    W = Ra2_ee - Ra1_eo @ v
    resid = R1pq - R0 @ v
    # leading forms as matrices on the same rows and columns
    a, c, e5 = 2.0, 2 + math.pi / 2, math.exp(0.2)
    ko, ke = colk[cod], colk[cev]
    co, ce = colc[cod], colc[cev]
    v0 = np.zeros_like(v)
    rho0 = np.zeros((int(r_pq.sum()), int(cev.sum())), complex)
    rpq_m, rpq_c = rowm[r_pq], chan[r_pq]
    rc_row = {int(mm): i for i, (mm, ch) in enumerate(zip(rpq_m, rpq_c)) if ch == "Rc"}
    oidx = {(str(cc), int(kk)): i for i, (cc, kk) in enumerate(zip(co, ko))}
    for j, (cc, kk) in enumerate(zip(ce, ke)):
        if kk == 0:
            continue
        sk = (-1) ** (abs(int(kk)) // 2)
        for sg in (1, -1):
            m = int(kk) + sg
            if abs(m) > K:
                continue
            if cc == "Q":
                v0[oidx[("P", m)], j] = sg * 1j * F["c0"]
            else:
                v0[oidx[("P", m)], j] = -c * F["p1c"] / 2
                v0[oidx[("Q", m)], j] = -sg * 1j * e5 * math.sqrt(a) * F["I"] / 2
                rho0[rc_row[m], j] = -sg * 1j * math.sqrt(a * c) * F["p1c"] * sk
    W0 = Ra2_ee - Ra1_eo @ v0
    rc_rows = np.array([ch == "Rc" for ch in rpq_c])
    sv = lambda X: np.linalg.svd(X, compute_uv=False)
    rows = []
    for K1 in Ks:
        msk = (np.abs(ke) >= K1) & (np.abs(ke) <= K - 2)
        mP = msk & (ce == "P")
        Effp = np.vstack([eps * Ra1_oe[:, msk], eps * resid[:, msk], eps ** 2 * W[:, msk]])
        Lead = np.vstack([eps * Ra1_oe[:, msk], (eps / math.sqrt(2)) * rho0[:, msk], eps ** 2 * W0[:, msk]])
        drho = R1pq[np.ix_(rc_rows, mP)] - rho0[np.ix_(rc_rows, mP)]
        row = {"K1": K1, "n_cols": int(msk.sum()), "Effprime_sigma_min_over_eps2": float(sv(Effp)[-1] / eps ** 2),
               "leading_sigma_min_over_eps2": float(sv(Lead)[-1] / eps ** 2),
               "norm_v_minus_v0": float(sv(v[:, msk] - v0[:, msk])[0]), "norm_W_minus_W0": float(sv(W[:, msk] - W0[:, msk])[0]),
               "norm_delta_rho": float(sv(drho)[0]) if drho.size else 0.0, "norm_v": float(sv(v[:, msk])[0])}
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = {"npz": npz, "eps": eps, "K": K, "R0_columns_orthogonal": gram_off, "rows": rows, "wall_s": time.time() - t0,
           "label": "numerically observed (6B's expansion, complex basis, both sectors); compare with the proved bounds"}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({x: y for x, y in res.items() if x != "rows"}))


def hybrid(out, npz, bound_json, K1):
    """Floating-point evaluation of (RI) on 6B's band: sigma_min of [eps Ra1; eps sqrt((1-tau)/2) rho_hyb;
    eps^2 sqrt(1-tau') W_hyb] squared, minus eta_h + eta_W, with exact entries on |k| < K1 and the leading symbol above."""
    t0 = time.time()
    Bj = json.load(open(bound_json))
    eps = Bj["eps"]
    row = [r for r in Bj["rows"] if r["K1"] == K1][0]
    tau, taup = row["refined_tau"], row["refined_tau_prime"]
    eta_h = eps ** 2 * (1 / tau - 1) * row["e_rho_upper"] ** 2 / 2
    eta_W = eps ** 4 * (1 / taup - 1) * row["e_W_upper"] ** 2
    F = float_consts()
    z = np.load(npz)
    K, M = int(z["K"]), int(z["M"])
    nm = 2 * M + 1
    nrow = 4 * nm + 1
    rowm = np.zeros(nrow, int)
    chan = np.empty(nrow, dtype=object)
    for co, name in enumerate(("OP", "OQ", "Rc")):
        rowm[co * nm:(co + 1) * nm] = np.arange(-M, M + 1)
        chan[co * nm:(co + 1) * nm] = name
    chan[3 * nm] = "Lc"
    rowm[3 * nm + 1:] = np.arange(-M, M + 1)
    chan[3 * nm + 1:] = "Ra"
    colk = np.concatenate([np.arange(-K, K + 1), np.arange(-K, K + 1)])
    colc = np.array(["P"] * (2 * K + 1) + ["Q"] * (2 * K + 1))
    odd_r = (rowm % 2 == 1) & (chan != "Lc")
    ev_r = (rowm % 2 == 0) & (chan != "Lc")
    r_pq = odd_r & np.isin(chan, ["OP", "Rc", "OQ"])
    r_rao, r_rae = odd_r & (chan == "Ra"), ev_r & (chan == "Ra")
    cod, cev = colk % 2 == 1, colk % 2 == 0
    R0 = z["R0"][np.ix_(r_pq, cod)]
    nrm2 = np.sum(np.abs(R0) ** 2, axis=0)
    R0p = R0.conj().T / nrm2[:, None]
    R1 = z["R1"]
    R1pq, Ra1_oe, Ra1_eo = R1[np.ix_(r_pq, cev)], R1[np.ix_(r_rao, cev)], R1[np.ix_(r_rae, cod)]
    del R1
    Ra2_ee = z["R2"][np.ix_(r_rae, cev)]
    v = R0p @ R1pq
    W = Ra2_ee - Ra1_eo @ v
    resid = R1pq - R0 @ v
    a, c, e5 = 2.0, 2 + math.pi / 2, math.exp(0.2)
    ko, ke = colk[cod], colk[cev]
    co, ce = colc[cod], colc[cev]
    v0 = np.zeros_like(v)
    rho0 = np.zeros((int(r_pq.sum()), int(cev.sum())), complex)
    rpq_m, rpq_c = rowm[r_pq], chan[r_pq]
    rc_rows = np.array([ch == "Rc" for ch in rpq_c])
    rc_row = {int(mm): i for i, (mm, ch) in enumerate(zip(rpq_m, rpq_c)) if ch == "Rc"}
    oidx = {(str(cc), int(kk)): i for i, (cc, kk) in enumerate(zip(co, ko))}
    for j, (cc, kk) in enumerate(zip(ce, ke)):
        if kk == 0:
            continue
        sk = (-1) ** (abs(int(kk)) // 2)
        for sg in (1, -1):
            m = int(kk) + sg
            if abs(m) > K:
                continue
            if cc == "Q":
                v0[oidx[("P", m)], j] = sg * 1j * F["c0"]
            else:
                v0[oidx[("P", m)], j] = -c * F["p1c"] / 2
                v0[oidx[("Q", m)], j] = -sg * 1j * e5 * math.sqrt(a) * F["I"] / 2
                rho0[rc_row[m], j] = -sg * 1j * math.sqrt(a * c) * F["p1c"] * sk
    W0 = Ra2_ee - Ra1_eo @ v0
    low = np.abs(ke) < K1
    band = np.abs(ke) <= K - 2
    rho_h = rho0.copy()
    rho_h[np.ix_(rc_rows, low & (ce == "P"))] = R1pq[np.ix_(rc_rows, low & (ce == "P"))]
    W_h = W0.copy()
    W_h[:, low] = W[:, low]
    Hm = np.vstack([eps * Ra1_oe[:, band], eps * math.sqrt((1 - tau) / 2) * rho_h[:, band], eps ** 2 * math.sqrt(1 - taup) * W_h[:, band]])
    sH = float(np.linalg.svd(Hm, compute_uv=False)[-1])
    Effp = np.vstack([eps * Ra1_oe[:, band], eps * resid[:, band], eps ** 2 * W[:, band]])
    sE = float(np.linalg.svd(Effp, compute_uv=False)[-1])
    # (RI) subtracts eta_h on the h component only (it is absorbed pointwise there), so form the Gram matrix
    G = Hm.conj().T @ Hm
    G[np.diag_indices_from(G)] -= eta_h * (ce[band] == "P")
    s2 = float(np.linalg.eigvalsh(G)[0]) - eta_W
    res = {"npz": npz, "eps": eps, "K": K, "K1": K1, "tau": tau, "tau_prime": taup, "eta_h_over_eps4": eta_h / eps ** 4,
           "eta_W_over_eps4": eta_W / eps ** 4, "hybrid_sigma_min_over_eps2": sH / eps ** 2,
           "RI_lambda_min_over_eps4": s2 / eps ** 4, "RI_s_over_eps2": (math.sqrt(s2) / eps ** 2) if s2 > 0 else None,
           "Effprime_sigma_min_over_eps2": sE / eps ** 2,
           "targets_over_eps2": {"crude ||R0+ R1pq|| <= 34.29": 1.84, "||R0+ R1pq|| <= 1.5": 0.38}, "wall_s": time.time() - t0,
           "label": "numerically observed, finite band |k| <= K - 2, floating point; not a certificate of (RI)"}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


def low_deviations(npz, Ks):
    """Norms of the actual-minus-symbol deviations of rho and W restricted to the even modes |k| < K1 (6B's matrices;
    the symbol is the same multiplication operator on every mode, k = 0 included)."""
    F = float_consts()
    z = np.load(npz)
    K, M = int(z["K"]), int(z["M"])
    nm = 2 * M + 1
    nrow = 4 * nm + 1
    rowm = np.zeros(nrow, int)
    chan = np.empty(nrow, dtype=object)
    for co, name in enumerate(("OP", "OQ", "Rc")):
        rowm[co * nm:(co + 1) * nm] = np.arange(-M, M + 1)
        chan[co * nm:(co + 1) * nm] = name
    chan[3 * nm] = "Lc"
    rowm[3 * nm + 1:] = np.arange(-M, M + 1)
    chan[3 * nm + 1:] = "Ra"
    colk = np.concatenate([np.arange(-K, K + 1), np.arange(-K, K + 1)])
    colc = np.array(["P"] * (2 * K + 1) + ["Q"] * (2 * K + 1))
    odd_r = (rowm % 2 == 1) & (chan != "Lc")
    ev_r = (rowm % 2 == 0) & (chan != "Lc")
    r_pq = odd_r & np.isin(chan, ["OP", "Rc", "OQ"])
    r_rae = ev_r & (chan == "Ra")
    cod = colk % 2 == 1
    sel = (colk % 2 == 0) & (np.abs(colk) < max(Ks))
    R0 = z["R0"][np.ix_(r_pq, cod)]
    nrm2 = np.sum(np.abs(R0) ** 2, axis=0)
    R0p = R0.conj().T / nrm2[:, None]
    R1 = z["R1"]
    R1pq, Ra1_eo = R1[np.ix_(r_pq, sel)], R1[np.ix_(r_rae, cod)]
    del R1
    Ra2 = z["R2"][np.ix_(r_rae, sel)]
    v = R0p @ R1pq
    W = Ra2 - Ra1_eo @ v
    a, c, e5 = 2.0, 2 + math.pi / 2, math.exp(0.2)
    ko, co = colk[cod], colc[cod]
    ke, ce = colk[sel], colc[sel]
    rpq_m, rpq_c = rowm[r_pq], chan[r_pq]
    rc_rows = np.array([ch == "Rc" for ch in rpq_c])
    rc_row = {int(mm): i for i, (mm, ch) in enumerate(zip(rpq_m, rpq_c)) if ch == "Rc"}
    oidx = {(str(cc), int(kk)): i for i, (cc, kk) in enumerate(zip(co, ko))}
    v0 = np.zeros_like(v)
    rho0 = np.zeros((int(r_pq.sum()), int(sel.sum())), complex)
    for j, (cc, kk) in enumerate(zip(ce, ke)):
        sk = (-1) ** (abs(int(kk)) // 2)
        for sg in (1, -1):
            m = int(kk) + sg
            if cc == "Q":
                v0[oidx[("P", m)], j] = sg * 1j * F["c0"]
            else:
                v0[oidx[("P", m)], j] = -c * F["p1c"] / 2
                v0[oidx[("Q", m)], j] = -sg * 1j * e5 * math.sqrt(a) * F["I"] / 2
                rho0[rc_row[m], j] = -sg * 1j * math.sqrt(a * c) * F["p1c"] * sk
    W0 = Ra2 - Ra1_eo @ v0
    out = {}
    for K1 in Ks:
        lowc = np.abs(ke) < K1
        lowP = lowc & (ce == "P")
        dr = R1pq[np.ix_(rc_rows, lowP)] - rho0[np.ix_(rc_rows, lowP)]
        dW = W[:, lowc] - W0[:, lowc]
        out[K1] = {"n_modes": int(len(set(int(x) for x in ke[lowc]))), "e_rho_low": float(np.linalg.norm(dr, 2)),
                   "e_W_low": float(np.linalg.norm(dW, 2)), "e_v_low": float(np.linalg.norm(v[:, lowc] - v0[:, lowc], 2))}
    return out


def upcheck(out, npz, bound_json):
    """Uncertainty-principle sufficient condition (section 10.5), floating point: with Q_eta = Q_tau - eta_h' e_h e_h^T -
    eta_W' I (high-band errors, factor 2 from the low/high split), lambda = lambda_min(Q_eta), H = det/Q_eta_gg,
    c_UP = kB n <1/H>/(1 - alpha) + kW n <1/lambda>/alpha with kB = eps^2 (1/tau - 1) e_low_rho^2,
    kW = 2 eps^4 (1/tau' - 1) e_low_W^2, n the number of low modes; sigma_min(Eff')^2 >= (1 - c_UP) min lambda."""
    t0 = time.time()
    Bj = json.load(open(bound_json))
    eps = Bj["eps"]
    cst = {n: 0.5 * (v[0] + v[1]) for n, v in Bj["constants"].items()}
    Ks = [6, 8, 12, 16]
    dev = low_deviations(npz, Ks)
    a, e5 = 2.0, math.exp(0.2)
    th = (np.arange(400000) + 0.5) * (math.pi / 2) / 400000
    cs, sn = np.cos(th), np.sin(th)
    ag, ah = -2 * a * e5 * cs, 2 * a * sn
    bh = cst["betaB"] * cs
    wg = 2 * a * (cst["rhoP"] * sn ** 2 - e5 * cs ** 2)
    wh = 2 * a * cst["kap"] * sn * cs
    rows = []
    for K1 in Ks:
        br = [r for r in Bj["rows"] if r["K1"] == K1][0]
        d = dev[K1]
        best = None
        for om in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            tau = 1 - om
            for taup in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                eh = eps ** 2 * (1 / tau - 1) * br["e_rho_upper"] ** 2
                eW = 2 * eps ** 4 * (1 / taup - 1) * br["e_W_upper"] ** 2
                qgg = eps ** 2 * ag ** 2 + eps ** 4 * (1 - taup) * wg ** 2 - eW
                qhh = eps ** 2 * (ah ** 2 + (1 - tau) * bh ** 2) + eps ** 4 * (1 - taup) * wh ** 2 - eh - eW
                qgh = eps ** 2 * ag * ah + eps ** 4 * (1 - taup) * wg * wh
                tr, det = qgg + qhh, qgg * qhh - qgh ** 2
                if det.min() <= 0:
                    continue
                lam = det / (tr / 2 + np.sqrt((tr / 2) ** 2 - det))
                H = det / qgg
                iL, iH = float(np.mean(1 / lam)), float(np.mean(1 / H))
                kB = eps ** 2 * (1 / tau - 1) * d["e_rho_low"] ** 2
                kW = 2 * eps ** 4 * (1 / taup - 1) * d["e_W_low"] ** 2
                for al in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                    cup = kB * d["n_modes"] * iH / (1 - al) + kW * d["n_modes"] * iL / al
                    fl2 = (1 - cup) * float(lam.min())
                    if best is None or fl2 > best["floor2"]:
                        best = {"floor2": fl2, "c_UP": cup, "tau": tau, "tau_prime": taup, "alpha": al,
                                "mean_inv_lambda_times_eps4": iL * eps ** 4, "mean_inv_H_times_eps3": iH * eps ** 3,
                                "min_lambda_over_eps4": float(lam.min()) / eps ** 4}
        row = {"K1": K1, "low": d, "best": best,
               "floor_over_eps2": (math.sqrt(best["floor2"]) / eps ** 2) if best and best["floor2"] > 0 else None}
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = {"npz": npz, "eps": eps, "rows": rows, "wall_s": time.time() - t0,
           "label": "numerically observed (6B's low-mode entries, floating point); a sufficient condition, not a certificate"}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "bound":
        bound(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]])
    elif mode == "check":
        check(sys.argv[2], sys.argv[3])
    elif mode == "numfloor":
        numfloor(sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5:]])
    elif mode == "hybrid":
        hybrid(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif mode == "upcheck":
        upcheck(sys.argv[2], sys.argv[3], sys.argv[4])
