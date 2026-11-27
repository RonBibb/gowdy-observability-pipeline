"""Interval certificate for the near-vertical family on one common background (route 1, v2).

Family at t = a (plan section 1, low_velocity_tail.tex l.227-235 generalized to winding K):
    P = P_h(a) + eps cos(K th),  Q = eps sin(K th),  P_t = -v*/a,  Q_t = 0,   v* = 1/2.
Tail variables at a: V = 1/2, W = -a eps K sin K th, X = 0, Y = a eps K e^{P_h(a)} e^{eps cos K th} cos K th.

Background on [a, c], c = a + d:  Z = (1/2, 0, 0, 0) + eps Z1 + R  with the exact linear mode
    V1 = -t p1'(t) cos K th,          W1 = -t K p1(t) sin K th,
    X1 = K e^{p0} t^{1/2} sin K(t-a) sin K th,   Y1 = K e^{p0} t^{1/2} cos K(t-a) cos K th,
p1'' + p1'/t + K^2 p1 = 0, p1(a) = 1, p1'(a) = 0, and e^{p0} = e^{P_h(a)} a^{1/2}.
Riemann variables a+- = (V - 1/2) +- W, b+- = X +- Y satisfy (v* = 1/2 exactly)
    a+_t + a+_th = ( W - b+ b-)/t,  a-_t - a-_th = (-W - b+ b-)/t,
    b+_t + b+_th = (b+/2 + a+ b-)/t, b-_t - b-_th = (b-/2 + a- b+)/t.
The remainder's Wiener norm rho = sum of the four ||r..||_A obeys
    rho(t) <= rho(a) + int_a^t [ rho + eps^2 F0 + eps F1 rho + F2 rho^2 ] ds/s,
F0 = 2 Bb^2 + 2 Ba Bb, F1 = 2 Bb + Ba, F2 = 1/2, Ba = c K >= ||a1+-||_A, Bb = K e^{p0} c^{1/2} >= ||b1+-||_A,
and a Gronwall bootstrap gives rho <= eps^2 r* on [a, c] for every eps in (0, eps_max].
Sup norms: |R_V|, |R_W| <= (||ra+|| + ||ra-||)/2, |R_X|, |R_Y| <= (||rb+|| + ||rb-||)/2, |(R_W, R_Y)| <= rho/2,
|(R_X, R_Y)| <= rho/sqrt2.

Usage: python -B nv_certificate.py K a_num/a_den Ph_num/Ph_den eps_max eps_point [delay]
       delay = 'quarter' (d = pi/(4K)) or a rational number.
"""
import json
import math
import platform
import sys
import time
from fractions import Fraction

import mpmath

from r1_common import (Bessel0Series, Mt_norm, bisect_extreme, delta_s, down, iv, ivq, ivstr, reverse_inequality, up)


def leading_s0_bisect(A_c, B_c, K, d):
    """sup_th |<L(th), L(th+2d)>| / (|L||L'|) for L = (-A sin K th, B cos K th), by bisection."""
    # Cancellation-free form: with S = A^2 + B^2 and D = A^2 - B^2,
    #   <L(th), L(th+2d)> = (S/2) cos 2Kd - (D/2) cos(2K th + 2Kd),
    #   |L(th)|^2 = S/2 - (D/2) cos 2K th.
    Ssum = A_c ** 2 + B_c ** 2
    Dif = A_c ** 2 - B_c ** 2
    c2d = iv.cos(2 * K * d)

    def f(TH):
        num = Ssum / 2 * c2d - Dif / 2 * iv.cos(2 * K * TH + 2 * K * d)
        n1 = Ssum / 2 - Dif / 2 * iv.cos(2 * K * TH)
        n2 = Ssum / 2 - Dif / 2 * iv.cos(2 * K * TH + 4 * K * d)
        return abs(num) / iv.sqrt(n1 * n2)
    return bisect_extreme(f, "max", 2048, 1e-7, 1e-6)


def leading_s0_x(A_c, B_c, K, d, n0=512, tol=1e-6, min_width=1e-7):
    """Rigorous sup over th of the leading-order shift correlation, reduced to x = cos(2K th + 2Kd) in [-1, 1]:
        s0^2 = max_x (S c2 - D x)^2 / ((S - D c2 x)^2 - D^2 s2^2 (1 - x^2)),
    S = A^2 + B^2, D = A^2 - B^2, c2 = cos 2Kd, s2 = sin 2Kd. Valid for interval delays as well.
    """
    S = A_c ** 2 + B_c ** 2
    D = A_c ** 2 - B_c ** 2
    c2, s2 = iv.cos(2 * K * d), iv.sin(2 * K * d)

    def f2(X):
        den = (S - D * c2 * X) ** 2 - D ** 2 * s2 ** 2 * (1 - X ** 2)
        assert den.a > 0
        return (S * c2 - D * X) ** 2 / den
    boxes = [iv.mpf([ivq(-1 + 2 * Fraction(j, n0)).a, ivq(-1 + 2 * Fraction(j + 1, n0)).b]) for j in range(n0)]
    best, final, evals = None, [], 0
    while boxes:
        new = []
        for B in boxes:
            v = f2(B)
            pv = f2(iv.mpf(B.mid))
            evals += 2
            best = pv.a if best is None else max(best, pv.a)
            if v.b <= best + tol or (B.b - B.a) < min_width:
                final.append(v.b)
            else:
                new += [iv.mpf([B.a, B.mid]), iv.mpf([B.mid, B.b])]
        boxes = new
        if len(final) + len(boxes) > 400000:
            raise RuntimeError("x-bisection budget exceeded")
    s0sq = iv.mpf(max(final))
    return {"certified_bound": up(iv.sqrt(s0sq)), "best_point_value": float(iv.sqrt(iv.mpf(best)).a),
            "final_boxes": len(final), "evaluations": evals}


def hs_norm_Y_parts(K, s, eps):
    """Upper/lower bounds for ||e^{eps cos K th} cos K th||_{H^s} (normalized coefficients).

    ||cos K th||_{H^s} = <K>^s / sqrt2. The remainder h = sum_{j>=1} eps^j cos^{j+1}/j! has
    ||cos^m(K th)||_{H^s} <= (1 + K^2 m^2)^{s/2}; the term ratio for j >= J+1 is <= eps 2^s/(J+2).
    """
    cosn = (1 + iv.mpf(K) ** 2) ** (iv.mpf(s) / 2) / iv.sqrt(2)
    J = 12
    h = iv.mpf(0)
    for j in range(1, J + 1):
        h += eps ** j * (1 + iv.mpf(K) ** 2 * (j + 1) ** 2) ** (iv.mpf(s) / 2) / math.factorial(j)
    tJ1 = eps ** (J + 1) * (1 + iv.mpf(K) ** 2 * (J + 2) ** 2) ** (iv.mpf(s) / 2) / math.factorial(J + 1)
    rr = eps * iv.mpf(2) ** s / (J + 2)
    assert rr.b < 1
    h += tJ1 / (1 - rr)
    return cosn, h


def certify(K, a, ph, eps_max, eps_pt, delay="quarter", s_list=(3, 4)):
    t0 = time.time()
    a_iv = ivq(a)
    if delay == "quarter":
        d = iv.pi / (4 * K)
    elif ":" in str(delay):
        lo, hi = (Fraction(x) for x in str(delay).split(":"))
        d = iv.mpf([ivq(lo).a, ivq(hi).b])      # every delay in [lo, hi] at once
    else:
        d = ivq(Fraction(delay))
    c = a_iv + d
    eph = iv.exp(ivq(ph))
    ep0 = eph * iv.sqrt(a_iv)
    ser = Bessel0Series(a, K, 1, 0, L=90)
    p_c, dp_c = ser.eval(d)
    A_c = c * K * p_c
    B_c = K * ep0 * iv.sqrt(c) * iv.cos(K * d)
    absA, absB = abs(A_c), abs(B_c)
    m_L = iv.mpf(min(absA.a, absB.a))
    assert m_L.a > 0
    # Uniform bound for any delay (no bisection): with phi = 2K th + 2Kd running over the circle,
    # |<L,L'>| <= (S/2)|cos 2Kd| + |D|/2 and |L||L'| >= S/2 - |D|/2, so
    # s0 <= (|cos 2Kd| + |D|/S) / (1 - |D|/S).  At the quarter turn s0 = |D|/S exactly.
    DS = abs(A_c ** 2 - B_c ** 2) / (A_c ** 2 + B_c ** 2)
    s0_analytic = (abs(iv.cos(2 * K * d)) + DS) / (1 - DS)
    if delay == "quarter":
        s0 = DS
        s0_up = up(s0)
        s0_check = {"theta_bisection": leading_s0_bisect(A_c, B_c, K, d), "x_bisection": leading_s0_x(A_c, B_c, K, d)}
    elif ":" in str(delay):
        # interval delay: a fixed grid of x-boxes (the delay width does not shrink under x-refinement)
        nx = 256 if d.a >= 0.2 else 8192          # short delays: 1 - s0^2 ~ 2.7 d^2 needs finer x-boxes
        s0_check = leading_s0_x(A_c, B_c, K, d, n0=nx, tol=0.0, min_width=2.02 / nx)
        s0_up = min(s0_check["certified_bound"], up(s0_analytic))
        s0 = iv.mpf(s0_up)
    else:
        s0_check = leading_s0_x(A_c, B_c, K, d)
        s0_up = min(s0_check["certified_bound"], up(s0_analytic))
        s0 = iv.mpf(s0_up)

    out = {"platform": platform.platform(), "mpmath": mpmath.__version__, "iv_dps": iv.dps,
           "parameters": {"K": K, "a": str(a), "P_h(a)": str(ph), "vstar": "1/2",
                          "delay": "pi/(4K)" if delay == "quarter" else str(delay),
                          "delay_interval": ivstr(d), "c_interval": ivstr(c),
                          "eps_set": f"(0, {eps_max}]", "eps_point": str(eps_pt)},
           "initial_fields_at_a": {
               "P": f"{ph} + eps cos({K} th)", "Q": f"eps sin({K} th)", "P_t": f"-1/(2*{a})", "Q_t": "0",
               "lambda_th": "2(VW+XY)/t = -eps K sin(K th)",
               "anchor": "lambda(a, 0) = 0, so lambda(a, th) = eps (cos(K th) - 1)",
               "marking": "th in R/2piZ and the Killing basis (x, y) fixed; no quotient by shifts or reflections"},
           "leading_order": {"p1(c)": ivstr(p_c), "p1'(c)": ivstr(dp_c),
                             "A_c = c K p1(c)": ivstr(A_c), "B_c = K e^{p0} c^{1/2} cos(Kd)": ivstr(B_c),
                             "axis_ratio_r = B_c/A_c": ivstr(B_c / A_c),
                             "s0_upper": s0_up, "s0_bisection_check": s0_check, "s0_analytic_upper": up(s0_analytic),
                             "abs_D_over_S": ivstr(DS),
                             "taylor_terms": ser.L, "taylor_radius_R": str(ser.R), "taylor_tail_B": float(ser.B)}}

    # ---------------- remainder bootstrap (uniform in eps in (0, eps_max])
    em = ivq(eps_max)
    Ba = c * K
    Bb = K * ep0 * iv.sqrt(c)
    F0 = 2 * Bb ** 2 + 2 * Ba * Bb
    F1 = 2 * Bb + Ba
    F2 = iv.mpf(1) / 2
    r_a = 2 * a_iv * K * eph * iv.exp(em)        # rho(a) <= eps^2 r_a
    lg = iv.log(c / a_iv)
    g = r_a + F0 * lg
    kappa0 = 1 + em * F1
    r_try = up(g * iv.exp(kappa0 * lg)) * 1.001
    r_star = iv.mpf(r_try)
    kappa = 1 + em * F1 + F2 * em ** 2 * r_star
    r_bound = g * iv.exp(kappa * lg)
    assert r_bound.b < r_star.a, "bootstrap does not close"
    rem = {"F0": up(F0), "F1": up(F1), "F2": 0.5, "rho_a_over_eps2": up(r_a), "log_c_over_a": ivstr(lg),
           "kappa_upper": up(kappa), "r_bound_over_eps2": up(r_bound), "r_star_over_eps2": r_try,
           "bootstrap_closes": True,
           "statement": "Wiener norm of the remainder (four Riemann variables) <= eps^2 r_star on [a,c]"}
    out["remainder"] = rem

    def regular_time(eps):
        e = eps
        s2d = iv.mpf(s0_up) + 2 * e * r_star / m_L
        assert s2d.b < 1
        mU = e * (m_L - e * r_star / 2) / c
        D1 = 2 * e * K * eph + iv.sqrt(2) * e ** 2 * r_star / a_iv
        vbar = e * c * K + e ** 2 * r_star / 2
        xbar = e * K * ep0 * iv.sqrt(c) + e ** 2 * r_star / 2
        pm = iv.mpf([-1, 1])
        Mt = Mt_norm(iv.mpf(1) / 2 + pm * vbar, pm * vbar, pm * xbar, pm * xbar)
        D0 = Mt / a_iv ** 2
        ineq = reverse_inequality(up(s2d), up(D0), up(D1), d)
        # explicit s = 0 constant of the reverse estimate (see NOTES.md, method section)
        Kst = iv.mpf(up(D1)) + d * iv.mpf(up(D0))
        G = 2 * iv.exp(2 * Kst * d)
        kap = iv.mpf(ineq["kappa_lower"])
        mUl = iv.mpf(down(mU))
        Ut_c = (iv.mpf(1) / 2 + vbar + xbar) / c
        om_c = xbar / c
        pref = iv.sqrt(c / a_iv) * G * (1 + G / kap)
        C_lam = pref / (2 * c * mUl)
        qmax = iv.mpf(max(1.0, up(1 / d)))
        C_V = pref * (qmax + Ut_c * (1 + om_c) / mUl + 1 / (2 * c) + om_c)
        return {"s_2d_upper": up(s2d), "min_abs_U_theta_c_lower": down(mU), "D0_upper": up(D0),
                "D1_upper": up(D1), "sup_Mt_upper": up(Mt), "inequality": ineq,
                "L2_constant_for_dlambda_theta_c": up(C_lam), "L2_constant_for_V_c_H1": up(C_V),
                "eps_times_C_lam": up(e * C_lam)}

    out["regular_time_uniform_eps_max"] = regular_time(em)
    out["regular_time_eps_point"] = regular_time(ivq(eps_pt))
    out["regular_time_uniform_eps_max"]["note"] = (
        "bounds evaluated at eps_max are nondecreasing in eps (s_2d, D0, D1) and hold for every eps in (0, eps_max];"
        " min|U_th(c)| >= eps (m_L - eps_max r*/2)/c > 0 there")
    out["regular_time_uniform_eps_max"]["min_abs_U_theta_c_over_eps_lower"] = down((m_L - em * r_star / 2) / c)

    # ---------------- tail smallness at tau0 = -log a
    small = {}
    for s in s_list:
        res = {}
        for label, e in (("eps_max", em), ("eps_point", ivq(eps_pt))):
            cosn, h = hs_norm_Y_parts(K, s, e)
            Wn = a_iv * e * K * (1 + iv.mpf(K) ** 2) ** (iv.mpf(s) / 2) / iv.sqrt(2)
            Yup = a_iv * e * K * eph * (cosn + h)
            Ylo = a_iv * e * K * eph * (cosn - h)
            Zup = iv.sqrt(Wn ** 2 + Yup ** 2)
            Zlo = iv.sqrt(Wn ** 2 + Ylo ** 2)
            dl = delta_s(s, Fraction(1, 2))
            res[label] = {"Z_norm_upper": up(Zup), "Z_norm_lower": down(Zlo), "W_norm": ivstr(Wn),
                          "Y_norm_upper": up(Yup), "delta": ivstr(dl), "rho_upper": up(Zup / dl),
                          "passes": bool(Zup.b < dl.a)}
        small[f"s={s}"] = res
    out["tail_smallness"] = small
    out["tail_A_s"] = {f"s={s}": ivstr(delta_s(s, Fraction(1, 2))) for s in s_list}
    out["wall_seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    K = int(sys.argv[1])
    a = Fraction(sys.argv[2])
    ph = Fraction(sys.argv[3])
    eps_max = Fraction(sys.argv[4])
    eps_pt = Fraction(sys.argv[5])
    delay = sys.argv[6] if len(sys.argv) > 6 else "quarter"
    print(json.dumps(certify(K, a, ph, eps_max, eps_pt, delay), indent=1))
