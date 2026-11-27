"""Explicit C_1, C_3 and local nonlinear radii at the Ernst node (route 1, v2 wave 2).

Ernst(a=8/5, k0=4, eps=3/25, P0=1/5, g=11/20, q=37/100), + branch, d = pi/(m + phi^-1), m = 16, 48; configuration A
(terminal orbit fields in H^{s+1}, lambda_th(c) in H^s, initial position fixed).

Linear constants by the d_th^m induction: d_th^m Z solves the level-0 equation (same w_t, w_th, M0) with forcing
H_m = -sum_{j>=1} C(m,j) [2 (d^j w_t) J d^{m-j} Z_t - 2 (d^j w_th) J d^{m-j} Z_th + (d^j M0) d^{m-j} Z],
so ||H_m|| <= sum_j q_{m,j} e_{m-j}, q_{m,j} = C(m,j)(2 sup|d^j w_t| + 2 sup|d^j w_th| + d sup||d^j M0||), and the level-0
constants K_0 = D1 + d D0, G_0 = 2 exp(2 K_0 d), kappa_0 = kappa_free - (G_0 - 2) apply at every level. With
Gamma_m >= ||d^m gamma|| / R, E_m >= sup_t e_m(t) / R (R = ||V(c)||_{H^{s+1}} + ||dlambda_th(c)||_{H^s}):
  Gamma_m = (G_0/kappa_0)[y_m + sum_{j>=1} C(m,j) Nu_j Gamma_{m-j} + d sum_j q_{m,j} E_{m-j}],
  E_m = G_0 [sum_{j>=0} C(m,j) Nu_j Gamma_{m-j} + y_m + d sum_j q_{m,j} E_{m-j}],
  C_s = (c/a)^{1/2} (sum_j C(s,j) E_j^2)^{1/2},
where Nu_j = sup|d^j nu| at c and y_m bounds the m-th theta-derivative of the measured terminal data (Leibniz with sup
bounds of theta-derivatives of 1/|U_th(c)|, U_t(c), omega(c), nu). Theta-derivative sups come from interval Taylor jets
in theta evaluated on boxes. D0, D1, s_2d are the certified values of ernst_control.json.

Nonlinear radius: the H^s energy argument of explicit_constants.py with H^s multiplier norms bounded from theta-derivative
sups: ||phi u||_{H^s}^2 = sum_p C(s,p)||d^p(phi u)||^2 <= x^T M x, M = sum_p C(s,p) a_p a_p^T, a_{p,k} = C(p,k) Phi_{p-k}
/ C(s,k)^{1/2}, x_k = C(s,k)^{1/2}||d^k u||, |x| = ||u||_{H^s}; lambda_max(M) by Gershgorin.

Usage: python -B ernst_constants.py workers n_t n_th > ernst_constants.json
"""
import json
import math
import platform
import sys
import time
from fractions import Fraction
from math import comb
from multiprocessing import Pool

import mpmath

from ernst_control import A, EPS, G, K0, Qc, SER, delay
from explicit_constants import M_alg
from r1_common import down, iv, ivq, up

NJ = 3                     # jet order (theta-derivatives up to 3)
ZERO = iv.mpf(0)


class Jet:
    __slots__ = ("c",)

    def __init__(self, c):
        self.c = list(c)

    @staticmethod
    def J(x):
        return x if isinstance(x, Jet) else Jet([iv.mpf(x)] + [ZERO] * NJ)

    def __add__(self, o):
        o = Jet.J(o)
        return Jet([p + q for p, q in zip(self.c, o.c)])

    __radd__ = __add__

    def __neg__(self):
        return Jet([-p for p in self.c])

    def __sub__(self, o):
        return self + (-Jet.J(o))

    def __rsub__(self, o):
        return Jet.J(o) + (-self)

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet([p * o for p in self.c])
        return Jet([sum((self.c[i] * o.c[k - i] for i in range(k + 1)), ZERO) for k in range(NJ + 1)])

    __rmul__ = __mul__

    def recip(self):
        a = self.c
        r = [1 / a[0]]
        for k in range(1, NJ + 1):
            r.append(-sum((a[i] * r[k - i] for i in range(1, k + 1)), ZERO) / a[0])
        return Jet(r)

    def __truediv__(self, o):
        if not isinstance(o, Jet):
            return Jet([p / o for p in self.c])
        return self * o.recip()

    def __rtruediv__(self, o):
        return Jet.J(o) * self.recip()

    def exp(self):
        a = self.c
        e = [iv.exp(a[0])]
        for k in range(1, NJ + 1):
            e.append(sum((i * a[i] * e[k - i] for i in range(1, k + 1)), ZERO) / k)
        return Jet(e)

    def sqrt(self):
        a = self.c
        s = [iv.sqrt(a[0])]
        for k in range(1, NJ + 1):
            s.append((a[k] - sum((s[i] * s[k - i] for i in range(1, k)), ZERO)) / (2 * s[0]))
        return Jet(s)

    def dsup(self):
        """sup over the box of |d^k f|, k = 0..NJ (upper ends)."""
        return [up(abs(self.c[k]) * math.factorial(k)) for k in range(NJ + 1)]


def trig(TH):
    """Jets of cos(k0 th), sin(k0 th) on the box TH."""
    x = K0 * TH
    cx, sx = iv.cos(x), iv.sin(x)
    cyc_c, cyc_s = [cx, -sx, -cx, sx], [sx, cx, -sx, -cx]
    return (Jet([cyc_c[n % 4] * iv.mpf(K0) ** n / math.factorial(n) for n in range(NJ + 1)]),
            Jet([cyc_s[n % 4] * iv.mpf(K0) ** n / math.factorial(n) for n in range(NJ + 1)]))


def fields(T, u, du, TH):
    """Tail variables V, W, X, Y, e^{-P}, e^{P} as theta-jets (Ernst + branch)."""
    g, q, e = ivq(G), ivq(Qc), ivq(EPS)
    sg = iv.sqrt(g * g + q * q)
    cs, sn = trig(TH)
    w = cs * (e * u)
    wt = cs * (e * du)
    wth = sn * (-e * K0 * u)
    ex = (w * sg).exp()
    emx = (w * (-sg)).exp()
    F = ex * ((1 + g / sg) / 2) + emx * ((1 - g / sg) / 2)
    dF = ex * ((sg + g) / 2) - emx * ((sg - g) / 2)
    Pw = dF / F
    V = 1 + Pw * wt * T
    W = -(Pw * wth) * T
    X = -(wth / F) * (T * q)
    Y = (wt / F) * (T * q)
    emP = F * (iv.exp(ivq(Fraction(1, 5))) * T)          # e^{-P} = e^{P0} t F
    eP = F.recip() * (iv.exp(-ivq(Fraction(1, 5))) / T)  # e^{P} = e^{-P0}/(t F)
    return V, W, X, Y, emP, eP


def mt_dsup(V, W, X, Y):
    sig = X * (1 - V) + W * Y
    S11 = 0.25 - X * X * 2 + Y * Y * 2
    S22 = 0.25 - (X * X - Y * Y) - V * V + W * W
    S12 = V * X - W * Y
    out = []
    for k in range(NJ + 1):
        f = math.factorial(k)
        a11, a22, a12, s = S11.c[k] * f, S22.c[k] * f, S12.c[k] * f, sig.c[k] * f
        nrm = abs(s) + abs(a11 + a22) / 2 + iv.sqrt(((a11 - a22) / 2) ** 2 + a12 ** 2)
        out.append(up(nrm))
    return out


def vec_dsup(J1, J2):
    return [up(iv.sqrt((J1.c[k] * math.factorial(k)) ** 2 + (J2.c[k] * math.factorial(k)) ** 2)) for k in range(NJ + 1)]


def tbox_u(i, n_t, d):
    h = d / n_t
    xm = (i + iv.mpf(0.5)) * h
    X = iv.mpf([(i * h).a, ((i + 1) * h).b])
    T = ivq(A) + X
    uX, duX = SER.eval(X)
    ddX = -duX / T - K0 ** 2 * uX
    um, dum = SER.eval(xm)
    pm = iv.mpf([-1, 1]) * h / 2
    u = um + duX * pm
    du = dum + ddX * pm
    u = iv.mpf([max(u.a, uX.a), min(u.b, uX.b)])
    du = iv.mpf([max(du.a, duX.a), min(du.b, duX.b)])
    return T, u, du


def slab_strip(args):
    i, n_t, n_th, m = args
    iv.dps = 20
    d = delay(m)
    T, u, du = tbox_u(i, n_t, d)
    Tlo = iv.mpf(T.a)
    period = 2 * iv.pi / K0
    keys = ("wt", "wth", "M0", "ap", "am", "bp", "bm", "X", "emP")
    best = {k: [0.0] * (NJ + 1) for k in keys}
    for j in range(n_th):
        TH = iv.mpf([(period * j / n_th).a, (period * (j + 1) / n_th).b])
        V, W, X, Y, emP, eP = fields(T, u, du, TH)
        vals = {"wt": (-(X / Tlo)).dsup(), "wth": (Y / Tlo).dsup(),
                "M0": [x / float(Tlo.a) ** 2 * (1 + 1e-12) for x in mt_dsup(V, W, X, Y)],
                "ap": (V - 0.5 + W).dsup(), "am": (V - 0.5 - W).dsup(), "bp": (X + Y).dsup(), "bm": (X - Y).dsup(),
                "X": X.dsup(), "emP": emP.dsup()}
        for k in keys:
            best[k] = [max(p, q) for p, q in zip(best[k], vals[k])]
    return best


def at_c(m, n_th=1024):
    iv.dps = 30
    d = delay(m)
    c = ivq(A) + d
    uc, duc = SER.eval(d)
    period = 2 * iv.pi / K0
    keys = ("nu", "zeta", "Ut", "wt", "wth", "W", "Vt", "X", "Y", "eP", "ePW")
    best = {k: [0.0] * (NJ + 1) for k in keys}
    for j in range(n_th):
        TH = iv.mpf([(period * j / n_th).a, (period * (j + 1) / n_th).b])
        V, W, X, Y, emP, eP = fields(c, uc, duc, TH)
        nrm = (W * W + Y * Y).sqrt()
        inv = nrm.recip()
        nu1, nu2 = W * inv, Y * inv
        vals = {"nu": vec_dsup(nu1, nu2), "zeta": (inv * c).dsup(), "Ut": vec_dsup(V / c, X / c),
                "wt": (X / c).dsup(), "wth": (Y / c).dsup(), "W": W.dsup(), "Vt": (V - 0.5).dsup(), "X": X.dsup(),
                "Y": Y.dsup(), "eP": eP.dsup(), "ePW": (eP * W / c).dsup()}
        for k in keys:
            best[k] = [max(p, q) for p, q in zip(best[k], vals[k])]
    return {"m": m, "sup_derivatives": best}


def leib(Phi, u, p):
    return sum(comb(p, j) * Phi[j] * u[p - j] for j in range(p + 1))


def linear_C(s, d, c, a, D0, D1, s2d, slab, atc):
    """C_s by the d_th^m induction; all bounds in units of R_s."""
    dd = float(up(d))
    K0_ = D1 + dd * D0
    G0 = 2 * math.exp(2 * K0_ * dd) * (1 + 1e-12)
    kfree = math.sqrt((1 - s2d) / 2) * (1 - 1e-12)
    kap0 = kfree - (G0 - 2)
    assert kap0 > 0
    cc = float(up(c))
    qmax = max(1.0, 1 / float(down(d)))
    Wt, Wth, Mo = slab["wt"], slab["wth"], slab["M0"]
    Nu, Ze, Ut, Wtc, Wthc = atc["nu"], atc["zeta"], atc["Ut"], atc["wt"], atc["wth"]
    q = {(m, j): comb(m, j) * (2 * Wt[j] + 2 * Wth[j] + dd * Mo[j]) for m in range(s + 1) for j in range(1, m + 1)}
    v = [1.0] * (s + 2)               # ||d^i V(c)|| <= R, i <= s+1
    lam = [1.0] * (s + 1)             # ||d^i dlambda_th(c)|| <= R, i <= s
    DthV = [v[p + 1] + leib(Wthc, v, p) for p in range(s + 1)]
    inner = [lam[p] / (2 * cc) + leib(Ut, DthV, p) for p in range(s + 1)]
    beta = [leib(Ze, inner, p) for p in range(s + 1)]
    yv = [qmax + leib(Nu, beta, mm) + v[mm] / (2 * cc) + leib(Wtc, v, mm) for mm in range(s + 1)]
    Gam, E = [], []
    for mm in range(s + 1):
        low_g = sum(comb(mm, j) * Nu[j] * Gam[mm - j] for j in range(1, mm + 1))
        forc = dd * sum(q[(mm, j)] * E[mm - j] for j in range(1, mm + 1))
        Gm = (G0 / kap0) * (yv[mm] + low_g + forc)
        Gam.append(Gm)
        em_c = Gm + low_g + yv[mm]
        E.append(G0 * (em_c + forc))
    Cs = math.sqrt(cc / float(down(a))) * math.sqrt(sum(comb(s, j) * E[j] ** 2 for j in range(s + 1))) * (1 + 1e-9)
    return {"s": s, "C_s_upper": Cs, "kappa_0_lower": kap0, "G_0_upper": G0, "K_0_upper": K0_, "Gamma": Gam, "E": E,
            "y": yv, "q": {f"{m},{j}": v_ for (m, j), v_ in q.items()}}


def mult(Phi, s):
    """H^s multiplier norm bound from theta-derivative sups Phi[0..s]."""
    M = [[iv.mpf(0)] * (s + 1) for _ in range(s + 1)]
    for p in range(s + 1):
        ap = [iv.mpf(comb(p, k)) * iv.mpf(Phi[p - k]) / iv.sqrt(comb(s, k)) if k <= p else iv.mpf(0) for k in range(s + 1)]
        for k in range(s + 1):
            for l in range(s + 1):
                M[k][l] += comb(s, p) * ap[k] * ap[l]
    lam = max(sum(up(abs(M[k][l])) for l in range(s + 1)) for k in range(s + 1))
    return math.sqrt(lam) * (1 + 1e-12)


def nonlinear(s, Cs, r, a, c, slab, atc):
    Ms = float(up(M_alg(s)))
    alpha = max(mult(slab["ap"], s), mult(slab["am"], s))
    beta = max(mult(slab["bp"], s), mult(slab["bm"], s))
    L1 = math.sqrt(4 * beta ** 2 + 2 * alpha ** 2)
    L2 = math.sqrt(6) * Ms
    cc, aa = float(up(c)), float(down(a))
    lg = math.log(cc / aa) * (1 + 1e-12)
    ca = math.exp(lg)
    r2 = math.sqrt(2)
    Psi0 = r2 * float(up(a))
    D0 = r2 * float(up(a)) * r
    Dstar = 2 * D0 * math.exp((1 + L1) * lg)
    Dmax = D0 * math.exp((1 + L1 + Ms / r2 * Dstar) * lg)
    assert Dmax < Dstar
    Psimax = Psi0 * math.exp((1 + L1 + L2 * Dmax) * lg)
    Ximax = L2 * Dmax * Psimax * lg * math.exp((1 + L1) * lg)
    dPmax = lg * Psimax / r2
    dPdiff = lg * Ximax / r2
    DPmax = lg * Dmax / r2
    EP = (math.exp(Ms * DPmax) - 1) / Ms
    xbar = mult(slab["X"], s)
    m_emP = mult(slab["emP"], s)
    vc, wc, xc, yc = mult(atc["Vt"], s), mult(atc["W"], s), mult(atc["X"], s), mult(atc["Y"], s)
    m_eP_c, m_ePPth = mult(atc["eP"], s), mult(atc["ePW"], s)
    O1 = lg * Ximax / r2 + Ximax / cc
    mbg = math.sqrt(wc ** 2 + vc ** 2 + yc ** 2 + xc ** 2)
    O3 = (2 / aa) * (Ximax / (2 * r2) + Ms * Psimax * Dmax / 2 + mbg * Ximax / r2)
    DQ = lg * m_emP * (Ms * EP * (Psimax / r2 + (xbar + Ms * Dmax / r2) * dPmax) + Ximax / r2
                       + Ms * (Dmax / r2) * dPmax + xbar * dPdiff)
    dDQ = (1 / aa) * (Ms * EP * (Psimax / r2 + (yc + Ms * Dmax / r2) * dPmax) + Ximax / r2
                      + Ms * (Dmax / r2) * dPmax + yc * dPdiff)
    O2 = m_eP_c * DQ + r2 * (m_ePPth * DQ + dDQ)
    total = (O1 + O2 + O3) * (1 + 1e-9)
    return {"r": r, "variation_upper": total, "variation_over_r_upper": total / r, "b_half_lower": 1 / (2 * Cs),
            "below": total < 1 / (2 * Cs), "Lambda1": L1, "M_s": Ms, "alpha": alpha, "beta": beta,
            "O1": O1, "O2": O2, "O3": O3}


def radius(s, Cs, a, c, slab, atc):
    lo, hi, r, best = 0.0, None, 1e-4, None
    for _ in range(200):
        try:
            res = nonlinear(s, Cs, r, a, c, slab, atc)
            ok = res["below"]
        except AssertionError:
            ok = False
        if ok:
            best, lo = res, r
            r = r * 2 if hi is None else (lo + hi) / 2
        else:
            hi = r
            r = (lo + hi) / 2
        if hi is not None and lo > 0 and (hi - lo) / hi < 1e-3:
            break
    return best


if __name__ == "__main__":
    workers, n_t, n_th = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    ec = json.load(open("ernst_control.json"))
    D0, D1 = ec["D0_tiled_upper"], ec["D1_tiled_upper"]
    with Pool(workers) as pool:
        strips = pool.map(slab_strip, [(i, n_t, n_th, 16) for i in range(n_t)])
        atcs = pool.map(at_c, [16, 48])
    slab = {k: [max(s_[k][j] for s_ in strips) for j in range(NJ + 1)] for k in strips[0]}
    out = {"platform": platform.platform(), "mpmath": mpmath.__version__, "jet_order": NJ,
           "tiling": {"t_boxes": n_t, "theta_boxes_per_period": n_th}, "slab_sup_theta_derivatives": slab,
           "note": "slab over [a, a + d16] x one period; it also covers the shorter slab of d48"}
    for entry in atcs:
        m = entry["m"]
        d = delay(m)
        c = ivq(A) + d
        atc = entry["sup_derivatives"]
        s2d = ec[f"m={m}"]["s_2d"]["certified_bound"]
        res = {"at_c_sup_theta_derivatives": atc}
        for s in (1, 3):
            lin = linear_C(s, d, c, ivq(A), D0, D1, s2d, slab, atc)
            rad = radius(s, lin["C_s_upper"], ivq(A), c, slab, atc)
            res[f"s={s}"] = {"linear": lin, "radius": rad}
        out[f"m={m}"] = res
        print(json.dumps({"m": m, "C1": res["s=1"]["linear"]["C_s_upper"], "C3": res["s=3"]["linear"]["C_s_upper"],
                          "r1": (res["s=1"]["radius"] or {}).get("r"), "r3": (res["s=3"]["radius"] or {}).get("r")}),
              file=sys.stderr, flush=True)
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
