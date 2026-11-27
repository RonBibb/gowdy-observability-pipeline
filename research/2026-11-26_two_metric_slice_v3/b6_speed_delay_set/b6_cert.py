#!/usr/bin/env python3
"""Route B6: interval certificates for the eps = 0 speed symbol at chosen delays, and exact-kernel enclosures.

usage:
  python -B b6_cert.py cert   OUT.json DELAY K0      DELAY in pi/2, pi/4, pi/3, 3pi/4, noble16, noble48
  python -B b6_cert.py kernel OUT.json k DGUESS      certified zero of u_k(2 + d) near DGUESS (float)

Symbol (T1's norms; readings D at s = 3, v in H^2, mean-normalized coefficients, <k> = sqrt(1 + k^2)):
  R(k) = 2|J0(2k)| / (|u_k(c)| <k> sqrt(1 + 2k^2)) (k >= 1),  R(0) = 1/(sqrt2 |ln(c/2)|),  C_v(d) = sup_k R(k).
Interval part (k <= K0): b6_bessel_iv (series enclosures, outward rounding).
Tail (k > K0), proved in DERIVATION_B6.md section 3: with w = sqrt(t/2) u, w'' + (k^2 + mu/t^2) w = 0 (mu = 1/4), the energy
A^2 = w'^2 + q w^2 and the Pruefer phase phi (w = A sin(phi)/sqrt(q), w' = A cos(phi), phi(2) = 0) give
  |u_k(c)| >= sqrt(2/c) |sin phi_k(c)| / sqrt(k^2 + 1/16),   R(k) <= sqrt(c/pi) k^{-3/2} / |sin phi_k(c)|,
using |J0(x)| < (2/(pi x))^{1/2} (N2's Nicholson proof), and
  phi_k(c) = k d + Delta_k,  Delta_k in [B/(k + sqrt(k^2 + mu/4)) - E_k, B/(2k) + E_k],  B = mu (1/2 - 1/c),
  E_k = (1/4) ln((k^2 + mu/4)/(k^2 + mu/c^2)) <= (mu/4)(1/4 - 1/c^2)/k^2.
Rational d = p pi/q: q | k gives |sin phi| >= sin(Delta_k), otherwise dist(k d, pi Z) >= pi/q.
Noble d = pi/(n0 + phi^-1): k ||k alpha|| >= 1/phi^2 for every k >= n0 (continued fraction [0; n0, 1, 1, ...]).
"""
import json
import math
import sys
import time
from fractions import Fraction as Fr

from mpmath import iv, mp, mpf

import b6_bessel_iv as B

MU = Fr(1, 4)


def delay_iv(name):
    """Interval enclosure of d at the current precision, and its arithmetic type."""
    if name == "noble16" or name == "noble48":
        n0 = 16 if name == "noble16" else 48
        return iv.pi / (n0 + (iv.sqrt(5) - 1) / 2), ("noble", n0)
    p, q = {"pi/2": (1, 2), "pi/4": (1, 4), "pi/3": (1, 3), "3pi/4": (3, 4), "2pi/3": (2, 3), "pi/6": (1, 6)}[name]
    return iv.pi * p / q, ("rational", p, q)


def tail_bound(name, K1):
    """Rigorous upper bound on sup_{k >= K1} R(k)."""
    B.set_dps(50)
    d, typ = delay_iv(name)
    c = 2 + d
    mu = B.ivq(MU)
    Bc = mu * (iv.mpf(1) / 2 - 1 / c)
    Ec = (mu / 4) * (iv.mpf(1) / 4 - 1 / (c * c))       # E_k <= Ec / k^2 <= (Ec / K1) / k
    lam_lo = Bc / (1 + iv.sqrt(1 + mu / (4 * K1 * K1))) - Ec / K1
    lam_hi = Bc / 2 + Ec / K1
    lam_abs = max(abs(lam_lo).b, abs(lam_hi).b)
    pref = iv.sqrt(c / iv.pi)
    out = {"K1": K1, "lambda_lo": B.lo(lam_lo), "lambda_hi": B.hi(lam_hi), "type": list(typ)}
    if typ[0] == "rational":
        q = typ[2]
        assert lam_lo.a > 0
        x = lam_lo                                       # |sin phi| >= sin(lam_lo/k) >= (lam_lo/k)(1 - lam_lo^2/(6 K1^2))
        res_div = pref / (iv.sqrt(K1) * x * (1 - x * x / (6 * K1 * K1)))
        delta = iv.pi / q - iv.mpf(lam_abs) / K1
        assert delta.a > 0
        res_ndiv = pref / (K1 * iv.sqrt(K1) * iv.sin(delta)) if q > 1 else iv.mpf(0)
        out["tail_k_multiple_of_q"] = B.hi(res_div)
        out["tail_k_not_multiple_of_q"] = B.hi(res_ndiv)
        out["tail"] = max(B.hi(res_div), B.hi(res_ndiv))
    else:
        n0 = typ[1]
        assert K1 >= n0
        g = (3 - iv.sqrt(5)) / 2                          # 1/phi^2
        y = iv.pi * g - iv.mpf(lam_abs)
        assert y.a > 0
        res = pref / (iv.sqrt(K1) * y * (1 - (iv.pi * g) ** 2 / (6 * K1 * K1)))
        out["k_norm_k_alpha_lower"] = B.lo(g)
        out["tail"] = B.hi(res)
    return out


def cert(outp, name, K0):
    t0 = time.time()
    rows = []
    best = None
    for k in range(0, K0 + 1):
        B.set_dps(60)
        d0, _ = delay_iv(name)
        chi = 2 + B.hi(d0)
        B.set_dps(B.dps_for(max(k, 1) * chi))
        d, _ = delay_iv(name)
        c = 2 + d
        R, X = B.R_symbol(k, c)
        row = {"k": k, "R_lo": B.lo(R), "R_hi": B.hi(R), "width_rel": float(R.delta) / float(R.mid), "dps": iv.dps}
        if X is not None:
            row["u_c"] = [B.lo(X["u"]), B.hi(X["u"])]
            row["J0_2k"] = [B.lo(X["J0_2k"]), B.hi(X["J0_2k"])]
        rows.append(row)
        if best is None or R.a > best[1].a:
            best = (k, R)
    kb, Rb = best
    other_hi = max(r["R_hi"] for r in rows if r["k"] != kb)
    tb = tail_bound(name, K0 + 1)
    certified = B.lo(Rb) > max(other_hi, tb["tail"])
    out = {"delay": name, "K0": K0, "argmax_k": kb, "Cv_interval": [B.lo(Rb), B.hi(Rb)],
           "max_upper_other_k_le_K0": other_hi, "tail": tb, "certified_sup_attained": bool(certified),
           "label": ("interval-certified: C_v(%s) = sup_k R(k) = R(%d) in [%.12g, %.12g]; every other k <= %d below %.9g; "
                     "every k > %d below %.9g (proved tail)" % (name, kb, B.lo(Rb), B.hi(Rb), K0, other_hi, K0, tb["tail"]))
           if certified else "not closed",
           "rows": rows, "wall_s": round(time.time() - t0, 2)}
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    top = sorted(rows, key=lambda r: -r["R_hi"])[:6]
    print("top rows:", [(r["k"], round(r["R_hi"], 6)) for r in top])


def u_mp(k, t):
    return mp.pi * (mp.besselj(0, 2 * k) * mp.bessely(0, k * t) - mp.bessely(0, 2 * k) * mp.besselj(0, k * t))


def kernel(outp, k, dguess):
    t0 = time.time()
    mp.dps = 60
    dstar = mp.findroot(lambda d: u_mp(k, 2 + d), mpf(dguess))
    # rational endpoints 1e-30 on either side of the high-precision root
    D = 10 ** 30
    n = int(mp.floor(dstar * D))
    dlo, dhi = Fr(n - 1, D), Fr(n + 2, D)
    B.set_dps(B.dps_for(k * 5) + 40)
    res = {}
    for tag, dq in (("lo", dlo), ("hi", dhi)):
        X = B.cross(k, 2 + B.ivq(dq))
        res[tag] = {"d": str(dq), "u_lo": mp.nstr(X["u"].a, 20), "u_hi": mp.nstr(X["u"].b, 20),
                    "sign": (1 if X["u"].a > 0 else (-1 if X["u"].b < 0 else 0))}
    signchange = res["lo"]["sign"] * res["hi"]["sign"] == -1
    # J0(2k), the speed of the kernel mode and the blow-up coefficient A_k on the whole cell
    C = 2 + iv.mpf([B.ivq(dlo).a, B.ivq(dhi).b])
    Xc = B.cross(k, C, deriv=True)
    J = Xc["J0_2k"]
    br = iv.sqrt(1 + iv.mpf(k * k))
    A = 2 * abs(J) / (abs(Xc["ud"]) * br * iv.sqrt(1 + 2 * iv.mpf(k * k)))
    speed_per_unit_H3 = 2 * abs(J) / br
    # McMahon estimate kd = n pi - (1/16 - 1/(8c))/k for comparison
    nq = int(round(k * float(dstar) / math.pi))
    cm = 2 + nq * math.pi / k
    mcm = nq * math.pi / k - (1 / 16 - 1 / (8 * cm)) / k ** 2
    out = {"k": k, "n_zero_index": nq, "d_star_mp60": mp.nstr(dstar, 45), "cell": [str(dlo), str(dhi)],
           "cell_width": float(dhi - dlo), "endpoint_enclosures": res, "sign_change_certified": bool(signchange),
           "J0_2k": [mp.nstr(J.a, 25), mp.nstr(J.b, 25)], "J0_2k_nonzero": bool(J.b < 0 or J.a > 0),
           "speed_change_dv": "dv = -2 J0(2k) f_k for f = (cos k th, 0) or (sin k th, 0); dP(c) = dQ(c) = dlambda(c) = 0 and "
                              "dlambda(2) = 0 identically at eps = 0",
           "speed_per_unit_H3_input": [B.lo(speed_per_unit_H3), B.hi(speed_per_unit_H3)],
           "u_prime_at_cell": [B.lo(Xc["ud"]), B.hi(Xc["ud"])],
           "A_k_blowup_coefficient": [B.lo(A), B.hi(A)],
           "mcmahon_estimate": mcm, "mcmahon_minus_exact": mcm - float(dstar),
           "distance_to_pi2": float(dstar) - math.pi / 2, "distance_to_pi4": float(dstar) - math.pi / 4,
           "label": "interval-certified" if (signchange and (J.b < 0 or J.a > 0)) else "not certified",
           "wall_s": round(time.time() - t0, 2)}
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "cert":
        cert(a[2], a[3], int(a[4]))
    elif a[1] == "kernel":
        kernel(a[2], int(a[3]), float(a[4]))
