"""Float64 orientation scan (not a certificate) of the two-ended free bound on route 1's background.

kappa_D^2 = (1/2) min_th (a_+^2 + a_-^2),  a_+- = |V0(c, th +- d) x nu_a(th)| / (|V0| |nu_a|),
V0(c, x) = (-A sin x, B cos x), A = p1(c), B = e^{P_h(c)} cos d;  nu_a(th) ~ (-sin th, e^{1/5} cos th).
Compared with the one-ended sqrt((1 - s0)/2). Delta_S, Delta_C: Bessel-0 against flat (position, velocity).
Usage: python -B explore_two_ended.py > explore_two_ended.json
"""
import json
import math

import numpy as np
from scipy.special import j0, j1, y0, y1

A_, MU, K = 2.0, 0.25, 1
EA = math.exp(0.2)


def p1(t):
    M = np.array([[j0(A_), y0(A_)], [-j1(A_), -y1(A_)]])
    al, be = np.linalg.solve(M, np.array([1.0, 0.0]))
    return al * j0(t) + be * y0(t)


def modes(d, kmax=64):
    a, c = A_, A_ + d
    dS, dC = [], []
    for k in range(kmax + 1):
        if k == 0:
            S1 = -math.sqrt(a * c) * math.log(c / a)
            C1 = math.sqrt(c / a) * (1 - 0.5 * math.log(c / a))
            Sf, Cf = -d, 1.0
        else:
            # y = z / sqrt(t): Bessel-0 in k t
            def solve(y_a, yp_a):
                M = np.array([[j0(k * a), y0(k * a)], [-k * j1(k * a), -k * y1(k * a)]])
                al, be = np.linalg.solve(M, np.array([y_a, yp_a]))
                return al * j0(k * c) + be * y0(k * c)
            w = math.sqrt(c) * solve(0.0, 1 / math.sqrt(a))           # w(a)=0, w'(a)=1
            z1 = math.sqrt(c) * solve(1 / math.sqrt(a), -0.5 / a ** 1.5)  # z(a)=1, z'(a)=0
            S1, C1 = -w, z1
            Sf, Cf = -math.sin(k * d) / k, math.cos(k * d)
        q = max(1 / d, k)
        dS.append(q * abs(S1 - Sf))
        dC.append(abs(C1 - Cf))
    return max(dS), max(dC), int(np.argmax(dS)), int(np.argmax(dC))


rows = []
th = 2 * np.pi * np.arange(1 << 15) / (1 << 15)
for d in np.round(np.arange(1.40, 1.90001, 0.005), 4):
    d = float(d)
    c = A_ + d
    Ac = p1(c)
    Bc = EA * math.sqrt(2 / c) * math.cos(d)
    nu = np.stack([-np.sin(th), EA * np.cos(th)])
    nu /= np.linalg.norm(nu, axis=0)

    def V0(x):
        return np.stack([-Ac * np.sin(x), Bc * np.cos(x)])
    Vp, Vm = V0(th + d), V0(th - d)
    ap = np.abs(Vp[0] * nu[1] - Vp[1] * nu[0]) / np.linalg.norm(Vp, axis=0)
    am = np.abs(Vm[0] * nu[1] - Vm[1] * nu[0]) / np.linalg.norm(Vm, axis=0)
    kD = math.sqrt(0.5 * float(np.min(ap ** 2 + am ** 2)))
    i = int(np.argmin(ap ** 2 + am ** 2))
    cpm = np.abs(np.sum(Vp * Vm, axis=0)) / (np.linalg.norm(Vp, axis=0) * np.linalg.norm(Vm, axis=0))
    one = math.sqrt(max(0.0, (1 - float(np.max(cpm))) / 2))
    dS, dC, kS, kC = modes(d)
    rows.append(dict(d=d, A=Ac, B=Bc, kappa_D=kD, theta_min=float(th[i]), one_ended=one, Delta_S=dS, Delta_C=dC,
                     k_S=kS, k_C=kC, Delta_tot=math.hypot(dS, dC), lhs_D=kD - math.hypot(dS, dC), lhs_A=one - dS,
                     minV0=float(min(np.min(np.linalg.norm(Vp, axis=0)), np.min(np.linalg.norm(Vm, axis=0))))))
print(json.dumps(dict(rows=rows), indent=1))
