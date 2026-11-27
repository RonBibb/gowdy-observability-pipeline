"""Positive control: the Ernst-node background of prop:ernst-node-metrics with route-1 enclosure code.

Ernst(a=8/5, k0=4, eps=3/25, P0=1/5, g=11/20, q=37/100), + branch, delays d = pi/(m + (sqrt5-1)/2), m = 16, 48.
Background (paper formulas, checked here by a float PDE residual): seed u with t u'' + u' + k0^2 t u = 0,
u(a) = 0, u'(a) = 1/a; w = eps u cos(k0 th); F = cosh(s w) + (g/s) sinh(s w), s = (g^2+q^2)^{1/2};
P_w = F'/F; tail variables V = t P_w w_t + 1, W = -t P_w w_th, X = -t q w_th/F, Y = t q w_t/F.
Everything depends on th only through k0 th, so slab suprema are taken over th in [0, 2pi/k0).

Route-1 code used: Bessel0Series (seed), Mt_norm, reverse_inequality, bisect_extreme (r1_common.py).

Usage: python -B ernst_control.py workers n_t n_th_per_period
"""
import json
import math
import platform
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

import mpmath
import numpy as np
from scipy.special import j0, j1, y0, y1

import r1_common as rc
from r1_common import Bessel0Series, Mt_norm, bisect_extreme, delta_s, down, iv, ivq, reverse_inequality, up

A = Fraction(8, 5)
K0 = 4
EPS = Fraction(3, 25)
G = Fraction(11, 20)
Qc = Fraction(37, 100)
SER = Bessel0Series(A, K0, 0, 1 / A, L=90, R=Fraction(3, 2))
REVIEW_D0 = "0.595652164660797937543441899725305597822355829"
REVIEW_D1 = "0.0561941062732033647750806464840377069851349708"


def consts():
    g, q, e = ivq(G), ivq(Qc), ivq(EPS)
    return g, q, e, iv.sqrt(g * g + q * q)


def geod(w, g, sg):
    ex, emx = iv.exp(sg * w), iv.exp(-sg * w)
    F = ((1 + g / sg) * ex + (1 - g / sg) * emx) / 2
    dF = ((sg + g) * ex - (sg - g) * emx) / 2
    return F, dF / F


def tail_vars(T, u, du, cosk, sink):
    g, q, e, sg = consts()
    w = e * u * cosk
    wt = e * du * cosk
    wth = -e * K0 * u * sink
    F, Pw = geod(w, g, sg)
    V = T * Pw * wt + 1
    W = -T * Pw * wth
    X = -T * q * wth / F
    Y = T * q * wt / F
    return V, W, X, Y


def delay(m):
    return iv.pi / (m + (iv.sqrt(5) - 1) / 2)


def strip(args):
    i, n_t, n_th, m, dps = args
    iv.dps = dps
    d = delay(m)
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
    period = 2 * iv.pi / K0
    worst0, worst1 = 0.0, 0.0
    Tlo = iv.mpf(T.a)
    for j in range(n_th):
        TH = iv.mpf([(period * j / n_th).a, (period * (j + 1) / n_th).b])
        V, W, Xv, Y = tail_vars(T, u, du, iv.cos(K0 * TH), iv.sin(K0 * TH))
        worst0 = max(worst0, up(Mt_norm(V, W, Xv, Y) / Tlo ** 2))
        worst1 = max(worst1, up(2 * iv.sqrt(Xv ** 2 + Y ** 2) / Tlo))
    return {"i": i, "D0": worst0, "D1": worst1, "du_lower": down(du)}


def at_c(m):
    iv.dps = 30
    d = delay(m)
    c = ivq(A) + d
    uc, duc = SER.eval(d)

    def UW(TH):
        V, W, X, Y = tail_vars(c, uc, duc, iv.cos(K0 * TH), iv.sin(K0 * TH))
        return W, Y

    def inner(TH):
        W1, Y1 = UW(TH)
        W2, Y2 = UW(TH + 2 * d)
        return abs(W1 * W2 + Y1 * Y2) / iv.sqrt((W1 ** 2 + Y1 ** 2) * (W2 ** 2 + Y2 ** 2))

    def norm(TH):
        W1, Y1 = UW(TH)
        return iv.sqrt(W1 ** 2 + Y1 ** 2) / c

    s2d = bisect_extreme(inner, "max", 8192, 2e-5, 1e-7)
    mU = bisect_extreme(norm, "min", 8192, 2e-6, 1e-7)
    return {"m": m, "delay": rc.ivstr(d), "u_c": rc.ivstr(uc), "u_prime_c": rc.ivstr(duc), "s_2d": s2d,
            "min_abs_U_theta_c": mU}


def single_box_bound(m):
    """One interval box for the whole slab: energy bounds |u'| <= 1/a, k0|u| <= 1/a, t in [a, c]."""
    iv.dps = 30
    d = delay(m)
    T = ivq(A) + iv.mpf([0, 1]) * d
    pm = iv.mpf([-1, 1])
    u = pm / (K0 * ivq(A))
    du = pm / ivq(A)
    V, W, X, Y = tail_vars(T, u, du, pm, pm)
    return up(Mt_norm(V, W, X, Y) / ivq(A) ** 2), up(2 * iv.sqrt(X ** 2 + Y ** 2) / ivq(A))


def residual_check():
    """Float check that the formulas solve the tail-theorem first-order system (central differences)."""
    a, k0, e, g, q = 1.6, 4, 0.12, 0.55, 0.37
    sg = math.hypot(g, q)
    def u_fun(t):
        u = (math.pi / 2) * (j0(k0 * a) * y0(k0 * t) - y0(k0 * a) * j0(k0 * t))
        du = (math.pi * k0 / 2) * (-j0(k0 * a) * y1(k0 * t) + y0(k0 * a) * j1(k0 * t))
        return u, du

    def fields(t, th):
        u, du = u_fun(t)
        w, wt, wth = e * u * np.cos(k0 * th), e * du * np.cos(k0 * th), -e * k0 * u * np.sin(k0 * th)
        F = np.cosh(sg * w) + g / sg * np.sinh(sg * w)
        Pw = (sg * np.sinh(sg * w) + g * np.cosh(sg * w)) / F
        return np.array([t * Pw * wt + 1, -t * Pw * wth, -t * q * wth / F, t * q * wt / F])

    th = np.linspace(0, 2 * np.pi, 257)[:-1]
    worst = 0.0
    for t in (1.65, 1.7, 1.75):
        ht, hth = 1e-4, 1e-4
        Zt = (fields(t + ht, th) - fields(t - ht, th)) / (2 * ht)
        Zth = (fields(t, th + hth) - fields(t, th - hth)) / (2 * hth)
        V, W, X, Y = fields(t, th)
        res = [Zt[0] + Zth[1] + (X * X - Y * Y) / t,
               Zt[1] + Zth[0] - W / t,
               Zt[2] + Zth[3] - (V * X - W * Y) / t,
               Zt[3] + Zth[2] - ((1 - V) * Y + W * X) / t]
        worst = max(worst, max(float(np.max(np.abs(r))) for r in res))
    u_a, du_a = u_fun(a)
    return {"max_abs_residual_central_diff_h1e-4": worst, "u(a)": u_a, "a u'(a)": a * du_a}


def ernst_tail():
    """At the node V(a) = 1 + g eps cos k0 th, W = X = 0, Y = q eps cos k0 th (u(a) = 0, a u'(a) = 1)."""
    out = {}
    g, q, e, sg = consts()
    for s in (3,):
        osc2 = (g * g + q * q) * e * e * (1 + iv.mpf(K0) ** 2) ** s / 2
        Z_half = iv.sqrt(iv.mpf(1) / 4 + osc2)
        dl = delta_s(s, Fraction(1, 2))
        out[f"s={s}"] = {"Z_norm_at_vstar_1/2": rc.ivstr(Z_half), "rho_at_vstar_1/2_lower": down(Z_half / dl),
                         "rho_lower_every_vstar": down(16 * rc.A_s(s)),
                         "argument": "mean V(a) = 1 exactly, so ||Z||_{H^s} >= |1 - v*| >= min(v*,1-v*) = 16 A_s delta"}
    return out


if __name__ == "__main__":
    workers, n_t, n_th = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    out = {"platform": platform.platform(), "mpmath": mpmath.__version__,
           "parameters": {"a": "8/5", "k0": 4, "eps": "3/25", "P0": "1/5", "g": "11/20", "q": "37/100",
                          "branch": "+", "delays": "pi/(m+(sqrt5-1)/2), m = 16, 48"},
           "tiling": {"t_boxes": n_t, "theta_boxes_per_period_2pi/k0": n_th,
                      "equivalent_theta_boxes_on_circle": n_th * K0}}
    out["formula_residual_check"] = residual_check()
    with Pool(workers) as pool:
        strips = pool.map(strip, [(i, n_t, n_th, 16, 20) for i in range(n_t)])
        atc = pool.map(at_c, [16, 48])
    D0_tiled = max(s["D0"] for s in strips)
    D1_tiled = max(s["D1"] for s in strips)
    out["D0_tiled_upper"] = D0_tiled
    out["D1_tiled_upper"] = D1_tiled
    out["seed_u_prime_lower_on_slab"] = min(s["du_lower"] for s in strips)
    D0_box, D1_box = single_box_bound(16)
    out["D0_single_box_upper"] = D0_box
    out["D1_single_box_upper"] = D1_box
    for entry in atc:
        m = entry["m"]
        d = delay(m)
        S = entry["s_2d"]["certified_bound"]
        entry["ratio_tiled"] = reverse_inequality(S, D0_tiled, D1_tiled, d)
        entry["ratio_review_constants"] = reverse_inequality(S, float(REVIEW_D0) * (1 + 1e-15), float(REVIEW_D1) * (1 + 1e-15), d)
        entry["ratio_single_box"] = reverse_inequality(S, D0_box, D1_box, d)
        out[f"m={m}"] = entry
    out["note"] = "D0, D1 are suprema over [a, a + d16] x T; they also bound the shorter slab for d48"
    out["ernst_tail_smallness"] = ernst_tail()
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
