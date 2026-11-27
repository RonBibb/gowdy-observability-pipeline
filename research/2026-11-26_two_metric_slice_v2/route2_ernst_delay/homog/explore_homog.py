"""Float64 orientation scan (not a certificate) of the homogeneous-reference variant on route 1's background.

Background (route 1): K = 1, a = 2, P_h(a) = 1/5, v* = 1/2, eps <= 3e-4; leading tangent at c:
L = (-A sin th, B cos th), A = c p1(c), B = e^{p0} c^{1/2} cos d, p1'' + p1'/t + p1 = 0, p1(2) = 1, p1'(2) = 0.
Variant: sqrt((1-s_2d)/2) - Delta1 > B_tr (exp(B_tr d (D1 + d D0r)) - 1),
  Delta1 = sup_k q_k |S1_k - Sfl_k| (Bessel-0 sine propagator against the flat one, component 1 only),
  B_tr = exp(max(1, mu (d/a)^2)/2), mu = 1/4,  D0r = sup ||M0 - diag(1/4, 0)/t^2||.
Usage: python -B explore_homog.py > explore_homog.json
"""
import json
import math

import numpy as np
from scipy.special import j0, j1, y0, y1

A_, K, PH, EPS = 2.0, 1, 0.2, 3e-4
MU = 0.25
EP0 = math.exp(PH) * math.sqrt(A_)


def p1(t):
    # p1 = al J0 + be Y0 with p1(a) = 1, p1'(a) = 0  (J0' = -J1, Y0' = -Y1)
    Ja, Ya, J1a, Y1a = j0(A_), y0(A_), j1(A_), y1(A_)
    M = np.array([[Ja, Ya], [-J1a, -Y1a]])
    al, be = np.linalg.solve(M, np.array([1.0, 0.0]))
    return al * j0(t) + be * y0(t)


def s0_lead(Ac, Bc, d, n=1 << 16):
    th = 2 * np.pi * np.arange(n) / n
    L1, L2 = -Ac * np.sin(th), Bc * np.cos(th)
    M1, M2 = -Ac * np.sin(th + 2 * d), Bc * np.cos(th + 2 * d)
    return float(np.max(np.abs(L1 * M1 + L2 * M2) / (np.hypot(L1, L2) * np.hypot(M1, M2))))


def delta1(a, c, d, kmax=64):
    vals = []
    for k in range(0, kmax + 1):
        if k == 0:
            s1 = math.sqrt(a * c) * math.log(a / c)
            sf = -d
        else:
            s1 = math.pi / 2 * math.sqrt(a * c) * (j0(k * c) * y0(k * a) - y0(k * c) * j0(k * a))
            sf = -math.sin(k * d) / k
        q = max(1 / d, k)
        vals.append(q * abs(s1 - sf))
    Btr = math.exp(0.5 * max(1.0, MU * (d / a) ** 2))
    tail = Btr * MU * d / (a * c * (kmax + 1))
    return max(vals), int(np.argmax(vals)), tail


def rstar(c):
    Ba, Bb = c * K, K * EP0 * math.sqrt(c)
    F0, F1 = 2 * Bb ** 2 + 2 * Ba * Bb, 2 * Bb + Ba
    r_a = 2 * A_ * K * math.exp(PH) * math.exp(EPS)
    lg = math.log(c / A_)
    g = r_a + F0 * lg
    r = g * math.exp((1 + EPS * F1) * lg) * 1.001
    for _ in range(5):
        r = g * math.exp((1 + EPS * F1 + 0.5 * EPS ** 2 * r) * lg) * 1.001
    return r


def mt_minus_h_bound(vbar, xbar):
    # worst case over the box dV, W in [-vbar, vbar], X, Y in [-xbar, xbar]
    sig = xbar * (1 + 0.5 + vbar) + vbar * xbar
    s11 = 2 * xbar ** 2
    s22 = xbar ** 2 + vbar * (1 + vbar) + vbar ** 2
    s12 = (0.5 + vbar) * xbar + vbar * xbar
    return sig + max(s11, s22) + s12


rows = []
for d in np.round(np.arange(1.40, 3.30001, 0.02), 4):
    d = float(d)
    c = A_ + d
    Ac, Bc = c * K * p1(c), K * EP0 * math.sqrt(c) * math.cos(K * d)
    mL = min(abs(Ac), abs(Bc))
    s0 = s0_lead(Ac, Bc, d)
    rs = rstar(c)
    s2d = s0 + 2 * EPS * rs / mL if mL > 0 else 1.0
    D1 = 2 * EPS * K * math.exp(PH) + math.sqrt(2) * EPS ** 2 * rs / A_
    vbar = EPS * c * K + EPS ** 2 * rs / 2
    xbar = EPS * K * EP0 * math.sqrt(c) + EPS ** 2 * rs / 2
    D0r = mt_minus_h_bound(vbar, xbar) / A_ ** 2
    D0 = 0.25 / A_ ** 2 + D0r
    Btr = math.exp(0.5 * max(1.0, MU * (d / A_) ** 2))
    dl, kmaxv, tail = delta1(A_, c, d)
    lhs0 = math.sqrt(max(0.0, (1 - s2d) / 2))
    rhs_flat = 2 * (math.exp(2 * d * (d * D0 + D1)) - 1)
    rhs_new = Btr * (math.exp(Btr * d * (D1 + d * D0r)) - 1)
    lhs_new = lhs0 - max(dl, tail)
    rows.append(dict(d=d, A=Ac, B=Bc, mL=mL, s0=s0, s2d=s2d, lhs=lhs0, Delta1=dl, k_at_Delta1=kmaxv, tail=tail,
                     D1=D1, D0r=D0r, rhs_flat=rhs_flat, ratio_flat=lhs0 / rhs_flat, rhs_new=rhs_new,
                     lhs_new=lhs_new, ratio_new=lhs_new / rhs_new, rstar=rs))
print(json.dumps(dict(rows=rows), indent=1))
