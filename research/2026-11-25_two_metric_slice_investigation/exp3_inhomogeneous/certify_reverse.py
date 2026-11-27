"""Interval certificate for the reverse-estimate inequality (ernst-reverse) at the Ernst common node.

Certified (mpmath.iv, outward rounding), for the decimal parameters a=1.6, k0=4, eps=0.12, P0=0.2,
g=0.55, q=0.37 and d = pi/(m + (sqrt5-1)/2):
  S  >= s_2d = sup_th |<nu(c,th), nu(c,th+2d)>|      (adaptive bisection of th-boxes covering [0, 2pi))
  m_U <= min_th |U_th(c,th)|                           (same)
  D1 >= 2 sup_{[a,c]x[0,2pi)} |omega|                  (t-boxes x th-boxes, and an analytic bound)
  D0 >= sup_{[a,c]x[0,2pi)} ||M_0||                    (t-boxes x th-boxes, ||sJ + S|| <= |s| + ||S||_2)
and then  sqrt((1-S)/2) > 2(exp(2d(d D0 + D1)) - 1)  with a certified ratio.

The node a is fixed by construction: u(t) = (pi/2)[J0(k0 a)Y0(k0 t) - Y0(k0 a)J0(k0 t)] vanishes at t=a
identically and a u'(a) = 1 by the Wronskian; nothing is solved for.
Bessel enclosures: the power series with geometric tail bounds of Experiment 2
(exp2_nonuniqueness/nodes_interval.py, iv_bessel), copied below with M_TERMS = 40 (x <= 7.2 here).
t-box enclosures of u, u': mean-value form around the box centre with the rigorous a priori bounds
|u'| <= 1/a, k0|u| <= 1/a, |u''| <= (1/a)(1/a + k0) on [a, inf), from the non-increasing energy
E = u'^2 + k0^2 u^2 (E' = -2u'^2/t, E(a) = 1/a^2).

Usage: python -B certify_reverse.py <workers> <N_t> <N_th> > certificate_reverse.json
"""
import json
import math
import platform
import sys
import time
from multiprocessing import Pool

import mpmath as mp

iv = mp.iv
iv.dps = 30
M_TERMS = 40


def _tail(first_bound, ratio):
    assert ratio < 1
    return first_bound / (1 - ratio)


def iv_bessel(x):
    """Interval enclosures (J0, J1, Y0, Y1) for an interval 0 < x <= 8 (Experiment 2's series)."""
    assert x.a > 0 and x.b <= 8
    s = x * x / 4
    sup_s = s.b
    one = iv.mpf(1)
    term, J0 = one, one
    for m in range(1, M_TERMS + 1):
        term = term * (-s) / (m * m)
        J0 = J0 + term
    nxt = (iv.mpf(sup_s) ** (M_TERMS + 1)) / (iv.mpf(math.factorial(M_TERMS + 1)) ** 2)
    r = iv.mpf(sup_s) / ((M_TERMS + 2) ** 2)
    J0 = J0 + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    term, S1 = one, one
    for m in range(1, M_TERMS + 1):
        term = term * (-s) / (m * (m + 1))
        S1 = S1 + term
    nxt = (iv.mpf(sup_s) ** (M_TERMS + 1)) / (iv.mpf(math.factorial(M_TERMS + 1)) * iv.mpf(math.factorial(M_TERMS + 2)))
    r = iv.mpf(sup_s) / ((M_TERMS + 2) * (M_TERMS + 3))
    S1 = S1 + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    J1 = x / 2 * S1
    H = iv.mpf(0)
    term = one
    S = iv.mpf(0)
    for m in range(1, M_TERMS + 1):
        H = H + one / m
        term = term * s / (m * m)
        S = S + (1 if m % 2 == 1 else -1) * H * term
    Hn = H + one / (M_TERMS + 1)
    nxt = Hn * (iv.mpf(sup_s) ** (M_TERMS + 1)) / (iv.mpf(math.factorial(M_TERMS + 1)) ** 2)
    r = 2 * iv.mpf(sup_s) / ((M_TERMS + 2) ** 2)
    S = S + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    Y0 = 2 / iv.pi * (iv.log(x / 2) + iv.euler) * J0 + 2 / iv.pi * S
    Hm = iv.mpf(0)
    term = one
    S = (Hm + (Hm + 1) - 2 * iv.euler) * term
    for m in range(1, M_TERMS + 1):
        Hm = Hm + one / m
        term = term * (-s) / (m * (m + 1))
        S = S + (Hm + (Hm + one / (m + 1)) - 2 * iv.euler) * term
    Hn1 = Hm + one / (M_TERMS + 1) + one / (M_TERMS + 2)
    nxt = (2 * Hn1 + 2 * iv.euler) * (iv.mpf(sup_s) ** (M_TERMS + 1)) / (
        iv.mpf(math.factorial(M_TERMS + 1)) * iv.mpf(math.factorial(M_TERMS + 2)))
    r = 2 * iv.mpf(sup_s) / ((M_TERMS + 2) * (M_TERMS + 3))
    S = S + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    Y1 = -2 / (iv.pi * x) + 2 / iv.pi * iv.log(x / 2) * J1 - x / (2 * iv.pi) * S
    return J0, J1, Y0, Y1


A = iv.mpf("1.6")
K0 = 4
EPS = iv.mpf("0.12")
P0 = iv.mpf("0.2")
G = iv.mpf("0.55")
Q = iv.mpf("0.37")
SIG = iv.sqrt(G * G + Q * Q)
J0A, J1A, Y0A, Y1A = iv_bessel(K0 * A)
U1_BOUND = 1 / A                      # |u'| <= 1/a
U0_BOUND = 1 / (K0 * A)               # |u| <= 1/(k0 a)
U2_BOUND = (1 / A) * (1 / A + K0)     # |u''| <= (1/a)(1/a + k0)


def up(x):
    """Float >= the mpf x (outward rounding of the float conversion)."""
    return math.nextafter(float(x), math.inf)


def down(x):
    return math.nextafter(float(x), -math.inf)


def delay(m):
    return iv.pi / (m + (iv.sqrt(5) - 1) / 2)


def seed_point(t):
    J0t, J1t, Y0t, Y1t = iv_bessel(K0 * t)
    u = iv.pi / 2 * (J0A * Y0t - Y0A * J0t)
    uprime = iv.pi * K0 / 2 * (-J0A * Y1t + Y0A * J1t)
    return u, uprime


def seed_box(t_mid, radius):
    u, uprime = seed_point(t_mid)
    pm = iv.mpf([-1, 1]) * radius
    u_box = u + uprime * pm + iv.mpf([-1, 1]) * (U2_BOUND / 2) * radius ** 2
    up_box = uprime + iv.mpf([-1, 1]) * U2_BOUND * radius
    return u_box, up_box


def seed_geodesic(w):
    """F = cosh(s w) + (g/s) sinh(s w) and P_w = (s sinh(s w) + g cosh(s w))/F via exponentials
    (mpmath.iv has no cosh/sinh)."""
    ex = iv.exp(SIG * w)
    emx = iv.exp(-SIG * w)
    F = ((1 + G / SIG) * ex + (1 - G / SIG) * emx) / 2
    Pw = ((SIG + G) * ex - (SIG - G) * emx) / (2 * F)
    return F, Pw


def frame_fields(T, u, uprime, cosk, sink):
    w = EPS * u * cosk
    w_t = EPS * uprime * cosk
    w_th = -EPS * K0 * u * sink
    F, Pw = seed_geodesic(w)
    Pt = -Pw * w_t - 1 / T
    Pth = -Pw * w_th
    om_t = Q * w_th / F       # e^P Q_t
    om_th = Q * w_t / F       # e^P Q_th
    return dict(F=F, Pt=Pt, Pth=Pth, om_t=om_t, om_th=om_th)


def box_bounds(T, u, uprime, TH):
    k_th = K0 * TH
    f = frame_fields(T, u, uprime, iv.cos(k_th), iv.sin(k_th))
    Pt, Pth, wt, wth = f["Pt"], f["Pth"], f["om_t"], f["om_th"]
    s = -wt / T - Pt * wt + Pth * wth
    alpha = 1 / (4 * T ** 2) - wt ** 2 + wth ** 2
    S11 = alpha - wt ** 2 + wth ** 2
    S22 = alpha - Pt ** 2 + Pth ** 2
    S12 = wt * Pt - wth * Pth
    normS = abs(S11 + S22) / 2 + iv.sqrt(((S11 - S22) / 2) ** 2 + S12 ** 2)
    M0 = abs(s) + normS
    D1 = 2 * iv.sqrt(wt ** 2 + wth ** 2)
    return up(M0.b), up(D1.b), down(f["F"].a)


def t_strip(args):
    i, n_t, n_th, m = args
    d = delay(m)
    h = d / n_t
    t_mid = A + (i + iv.mpf(0.5)) * h
    radius = h / 2
    T = t_mid + iv.mpf([-1, 1]) * radius
    u, upr = seed_box(t_mid, radius)
    worst_M0, worst_D1, min_F = 0.0, 0.0, float("inf")
    two_pi = 2 * iv.pi
    for j in range(n_th):
        TH = iv.mpf([(two_pi * j / n_th).a, (two_pi * (j + 1) / n_th).b])
        M0b, D1b, Fa = box_bounds(T, u, upr, TH)
        worst_M0, worst_D1, min_F = max(worst_M0, M0b), max(worst_D1, D1b), min(min_F, Fa)
    return {"i": i, "M0_upper": worst_M0, "D1_upper": worst_D1, "F_lower": min_F,
            "u_prime_lower": down(upr.a), "u_upper": up(u.b)}


def U_at_c(TH, uc, upc):
    k_th = K0 * TH
    cosk, sink = iv.cos(k_th), iv.sin(k_th)
    w = EPS * uc * cosk
    w_t = EPS * upc * cosk
    w_th = -EPS * K0 * uc * sink
    F, Pw = seed_geodesic(w)
    return -Pw * w_th, Q * w_t / F


def inner_abs_upper(TH, uc, upc, two_d):
    U1, U2 = U_at_c(TH, uc, upc)
    V1, V2 = U_at_c(TH + two_d, uc, upc)
    num = U1 * V1 + U2 * V2
    den = iv.sqrt((U1 ** 2 + U2 ** 2) * (V1 ** 2 + V2 ** 2))
    return abs(num) / den


def norm_lower(TH, uc, upc):
    U1, U2 = U_at_c(TH, uc, upc)
    return iv.sqrt(U1 ** 2 + U2 ** 2)


def bisect_extreme(fun, want, n0, tol, min_width, max_boxes=400000):
    """Rigorous sup (want='max', using upper ends) or inf (want='min', lower ends) over [0, 2pi)."""
    two_pi = 2 * iv.pi
    boxes = [iv.mpf([(two_pi * j / n0).a, (two_pi * (j + 1) / n0).b]) for j in range(n0)]
    best_point = None
    evaluated = 0
    final = []
    while boxes:
        new = []
        for B in boxes:
            val = fun(B)
            evaluated += 1
            mid = iv.mpf(B.mid)
            pv = fun(mid)
            evaluated += 1
            if want == "max":
                best_point = pv.a if best_point is None else max(best_point, pv.a)
                if val.b <= best_point + tol or (B.b - B.a) < min_width:
                    final.append(val.b)
                else:
                    new += [iv.mpf([B.a, B.mid]), iv.mpf([B.mid, B.b])]
            else:
                best_point = pv.b if best_point is None else min(best_point, pv.b)
                if val.a >= best_point - tol or (B.b - B.a) < min_width:
                    final.append(val.a)
                else:
                    new += [iv.mpf([B.a, B.mid]), iv.mpf([B.mid, B.b])]
        boxes = new
        if len(final) + len(boxes) > max_boxes:
            raise RuntimeError("box budget exceeded")
    bound = up(max(final)) if want == "max" else down(min(final))
    return {"certified_bound": bound, "best_point_value": float(best_point),
            "final_boxes": len(final), "evaluations": evaluated}


def at_c_quantities(m):
    d = delay(m)
    c = A + d
    uc, upc = seed_point(c)
    two_d = 2 * d
    s2d = bisect_extreme(lambda B: inner_abs_upper(B, uc, upc, two_d), "max", 8192, 2e-5, 1e-7)
    mU = bisect_extreme(lambda B: norm_lower(B, uc, upc), "min", 8192, 2e-6, 1e-7)
    return {"delay": [str(d.a), str(d.b)], "u_c": [str(uc.a), str(uc.b)], "u_prime_c": [str(upc.a), str(upc.b)],
            "s_2d": s2d, "min_abs_U_theta_c": mU}


def verdict(S_up, D0_up, D1_up, d):
    S = iv.mpf(S_up)
    lhs = iv.sqrt((1 - S) / 2)
    rhs = 2 * (iv.exp(2 * d * (d * iv.mpf(D0_up) + iv.mpf(D1_up))) - 1)
    return {"lhs_lower": down(lhs.a), "rhs_upper": up(rhs.b), "certified_ratio_lower": down((lhs / rhs).a),
            "inequality_certified": bool(lhs.a > rhs.b)}


if __name__ == "__main__":
    workers, n_t, n_th = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    d16 = delay(16)
    with Pool(workers) as pool:
        strips = pool.map(t_strip, [(i, n_t, n_th, 16) for i in range(n_t)])
        at_c = pool.map(at_c_quantities, [16, 48])
    D0_up = max(s["M0_upper"] for s in strips)
    D1_box = max(s["D1_upper"] for s in strips)
    F_low = min(s["F_lower"] for s in strips)
    up_low = min(s["u_prime_lower"] for s in strips)
    D1_analytic = up((2 * Q * EPS / (A * iv.exp(-SIG * EPS / (K0 * A)))).b)
    D1_up = min(D1_box, D1_analytic)
    out = {"platform": platform.platform(), "iv_dps": iv.dps, "bessel_terms": M_TERMS,
           "parameters": {"a": "1.6", "k0": 4, "eps": "0.12", "P0": "0.2", "g": "0.55", "q": "0.37",
                          "delays": "pi/(m+(sqrt5-1)/2), m=16 (primary), m=48 (secondary)"},
           "node_a": "fixed by construction (u(a)=0 identically, a u'(a)=1 by the Wronskian)",
           "boxes": {"t_boxes_on_[a,c]": n_t, "theta_boxes_on_[0,2pi)": n_th, "total_2d_boxes": n_t * n_th},
           "D0_upper": D0_up, "D1_upper_boxes": D1_box, "D1_upper_analytic": D1_analytic, "D1_used": D1_up,
           "F_lower_on_[a,c]x[0,2pi)": F_low, "u_prime_lower_on_[a,c]": up_low,
           "no_node_in_(a,c]": bool(up_low > 0),
           "primary": at_c[0], "secondary": at_c[1]}
    for key, entry, m in (("primary", at_c[0], 16), ("secondary", at_c[1], 48)):
        out[key]["inequality"] = verdict(entry["s_2d"]["certified_bound"], D0_up, D1_up, delay(m))
        out[key]["U_theta_c_has_no_zero"] = bool(entry["min_abs_U_theta_c"]["certified_bound"] > 0)
    out["note_secondary"] = ("D0 and D1 are suprema over [a, a+d] x [0,2pi), d the primary delay; they bound "
                             "the suprema over the shorter interval [a, a+d'] as well.")
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
