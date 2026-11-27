"""Route QB (wave C), step (ii) sharpened: the first-order terminal readings of f = (0, sin k0 th) computed explicitly,
with a rigorous error budget, at lam = 3/100, eps = 1e-4, d = pi/2.

Expansion in eps of the linearized (p, q) = (dP, dQ) equations about the background P = P_h + eps L + u,
Q = eps M + w_rem (L = p1 cos th + lam p2 cos 2th, M = q1 sin th + lam q2 sin 2th; route M2's linearization):
  order 0: p0 = 0, q0 = e^{-P_h(a)} sin(k0 (t-a))/k0 sin(k0 th)  (flat; q0(c) = 0 exactly at d = pi/2).
  order 1: p1'' + p1'/t - p1_thth = 2 e^{2P_h}(M_t q0_t - M_th q0_th),
           q1'' - q1_thth = -2 L_t q0_t + 2 L_th q0_th,  q1(a) = 0, q1_t(a) = -h w e^{-P_h(a)}, h = cos th + lam cos 2th.
  readings (order 1): V(c) = (p1(c), e^{P_h(c)} q1(c));  dlambda_th(c) = p1_th(c) - 2c e^{2P_h(c)} M_th(c) q0_t(c).
The P-component uses the Bessel-0 Green function G_k(c, tau) = (tau/c)^{1/2}[sin(k(c-tau))/k + e_k], |e_k| <= 0.0575/k^2
(route 2's comparison, transfer 1.044 for k >= 1/d); the Q-component is flat. Each mode integral is a midpoint sum over
NQ sub-intervals evaluated in intervals, plus a rigorous remainder (c-a) h^2/24 sup|f''|, sup|f''| from interval jets.
The eps^2 remainder of the readings is bounded separately (b1_qb_bracket_sharp.py).
usage: python -B b1_qb_first_order.py K0 NQ > out/qb_first_order_k64.json
"""
import json
import math
import os
import sys
import time
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)
sys.path.insert(0, os.path.join(H2C, "inputs"))

import mpmath  # noqa: E402

from h2c_lib import A_IV, E5, ZERO, iv, ivq, up, down, TJ, trig_jet  # noqa: E402
from h2_homog import Mode  # noqa: E402

LAM = ivq(Fraction(3, 100))


def main(k0, NQ):
    t0 = time.time()
    a = A_IV
    d = iv.pi / 2
    c = a + d
    jmax = int((float(d.b) + 0.5) // 0.25) + 1
    m1, m2 = Mode(1, 1, 0, jmax), Mode(2, 1, 0, jmax)
    ePa = 1 / E5                                   # e^{-P_h(a)}
    h = d / NQ
    ks = [k0 - 2, k0 - 1, k0 + 1, k0 + 2]
    # integrands (per unit eps), as functions of tau, x = tau - a:
    #  P-part for output mode k: sqrt(tau/c) sin(k(c-tau))/k * 2 e^{2P_h(tau)} e^{-P_h(a)} s_k(tau)
    #     s_{k0-1} = [q1' cos k0x - q1 sin k0x]/2,  s_{k0+1} = [-q1' cos k0x - q1 sin k0x]/2,
    #     s_{k0-2} = lam[q2' cos k0x - 2 q2 sin k0x]/2,  s_{k0+2} = lam[-q2' cos k0x - 2 q2 sin k0x]/2
    #  Q-part: sin(k(c-tau))/k * e^{-P_h(a)} u_k(tau)
    #     u_{k0+1} = -p1' cos k0x - p1 sin k0x,  u_{k0-1} = -p1' cos k0x + p1 sin k0x,
    #     u_{k0+2} = -lam p2' cos k0x - 2 lam p2 sin k0x,  u_{k0-2} = -lam p2' cos k0x + 2 lam p2 sin k0x
    def amp_P(k, x, q1, dq1, q2, dq2):
        if k == k0 - 1:
            return (dq1 * iv.cos(k0 * x) - q1 * iv.sin(k0 * x)) / 2
        if k == k0 + 1:
            return (-dq1 * iv.cos(k0 * x) - q1 * iv.sin(k0 * x)) / 2
        if k == k0 - 2:
            return LAM * (dq2 * iv.cos(k0 * x) - 2 * q2 * iv.sin(k0 * x)) / 2
        return LAM * (-dq2 * iv.cos(k0 * x) - 2 * q2 * iv.sin(k0 * x)) / 2

    def amp_Q(k, x, p1, dp1, p2, dp2):
        if k == k0 + 1:
            return -dp1 * iv.cos(k0 * x) - p1 * iv.sin(k0 * x)
        if k == k0 - 1:
            return -dp1 * iv.cos(k0 * x) + p1 * iv.sin(k0 * x)
        if k == k0 + 2:
            return -LAM * dp2 * iv.cos(k0 * x) - 2 * LAM * p2 * iv.sin(k0 * x)
        return -LAM * dp2 * iv.cos(k0 * x) + 2 * LAM * p2 * iv.sin(k0 * x)

    sumP = {k: ZERO for k in ks}
    sumQ = {k: ZERO for k in ks}
    absP = {k: ZERO for k in ks}
    for j in range(NQ):
        x = h * (j + iv.mpf(1) / 2)                # midpoint (interval)
        tau = a + x
        p1v, dp1v = m1.at(x)
        p2v, dp2v = m2.at(x)
        q1, dq1 = iv.cos(x), -iv.sin(x)
        q2, dq2 = iv.cos(2 * x), -2 * iv.sin(2 * x)
        e2Ph = iv.exp(2 * ivq(Fraction(1, 5))) * 2 / tau       # e^{2 P_h(tau)} = e^{2/5} (2/tau)
        sq = iv.sqrt(tau / c)
        for k in ks:
            gk = iv.sin(k * (c - tau)) / k
            fP = sq * gk * 2 * e2Ph * ePa * amp_P(k, x, q1, dq1, q2, dq2)
            fQ = gk * ePa * amp_Q(k, x, p1v, dp1v, p2v, dp2v)
            sumP[k] += fP * h
            sumQ[k] += fQ * h
            absP[k] += abs(sq * 2 * e2Ph * ePa * amp_P(k, x, q1, dq1, q2, dq2)) * h
    # rigorous second-derivative bounds of the integrands on [a, c] (interval jets on 64 coarse boxes)
    M2P = {k: ZERO for k in ks}
    M2Q = {k: ZERO for k in ks}
    nb = 64
    for j in range(nb):
        X = iv.mpf([(d * j / nb).a, (d * (j + 1) / nb).b])
        T = a + X
        n = 2
        cx = trig_jet("cos", 1, X, n)
        sx = trig_jet("sin", 1, X, n)
        c2x = trig_jet("cos", 2, X, n)
        s2x = trig_jet("sin", 2, X, n)
        ck0 = trig_jet("cos", k0, X, n)
        sk0 = trig_jet("sin", k0, X, n)
        Tj = TJ([T, iv.mpf(1), ZERO])
        e2Ph = Tj.pow(iv.mpf(-1)) * (iv.exp(2 * ivq(Fraction(1, 5))) * 2)
        sq = Tj.pow(iv.mpf(1) / 2) * (1 / iv.sqrt(c))
        y1, dy1 = m1.at(X)
        y2, dy2 = m2.at(X)
        P1 = TJ([y1, dy1, (-dy1 / T - y1) / 2])
        P2 = TJ([y2, dy2, (-dy2 / T - 4 * y2) / 2])
        dP1 = TJ([dy1, -dy1 / T - y1, ZERO])
        dP2 = TJ([dy2, -dy2 / T - 4 * y2, ZERO])
        # d^2 of p1', p2' (third derivative of p_k) enclosed crudely: |p_k'''| <= |d/dt(-p'/t - k^2 p)|
        ddd1 = abs(dy1) / T ** 2 + (abs(-dy1 / T - y1)) / T + abs(dy1)
        ddd2 = abs(dy2) / T ** 2 + (abs(-dy2 / T - 4 * y2)) / T + 4 * abs(dy2)
        dP1.c[2] = iv.mpf([-ddd1.b, ddd1.b]) / 2
        dP2.c[2] = iv.mpf([-ddd2.b, ddd2.b]) / 2
        for k in ks:
            sk = TJ([iv.sin(k * (c - T)), -k * iv.cos(k * (c - T)), -k * k * iv.sin(k * (c - T)) / 2]) * (iv.mpf(1) / k)
            if k == k0 - 1:
                aP = (sx * (-1) * ck0 - cx * sk0) * (iv.mpf(1) / 2)
                aQ = dP1 * ck0 * (-1) + P1 * sk0
            elif k == k0 + 1:
                aP = (sx * ck0 - cx * sk0) * (iv.mpf(1) / 2)
                aQ = dP1 * ck0 * (-1) - P1 * sk0
            elif k == k0 - 2:
                aP = (s2x * (-2) * ck0 - c2x * sk0 * 2) * (LAM / 2)
                aQ = dP2 * ck0 * (-LAM) + P2 * sk0 * (2 * LAM)
            else:
                aP = (s2x * 2 * ck0 - c2x * sk0 * 2) * (LAM / 2)
                aQ = dP2 * ck0 * (-LAM) - P2 * sk0 * (2 * LAM)
            fP = sq * sk * e2Ph * aP * (2 * ePa)
            fQ = sk * aQ * ePa
            M2P[k] = iv.mpf(max(M2P[k].b, abs(fP.der(2)).b))
            M2Q[k] = iv.mpf(max(M2Q[k].b, abs(fQ.der(2)).b))
    quad = {k: (d * h ** 2 / 24 * M2P[k], d * h ** 2 / 24 * M2Q[k]) for k in ks}
    # Bessel Green correction for the P-part: |e_k| <= 0.0575/k^2 (times the integral of |amplitude| sqrt(tau/c))
    Bc = {k: iv.mpf(0.0575 * 1.0001) / k ** 2 * absP[k] for k in ks}
    # data term of q1: q1_t(a) = -h w e^{-P_h(a)}; h w = (sin(k0+1)th + sin(k0-1)th)/2 + lam(sin(k0+2)th + sin(k0-2)th)/2
    data = {}
    for k in ks:
        coef = -ePa / 2 if abs(k - k0) == 1 else -ePa * LAM / 2
        data[k] = iv.sin(k * d) / k * coef
    A, Bq = {}, {}
    for k in ks:
        A[k] = sumP[k] + iv.mpf([-1, 1]) * (quad[k][0].b + Bc[k].b)
        Bq[k] = sumQ[k] + data[k] + iv.mpf([-1, 1]) * quad[k][1].b
    EPc = E5 * iv.sqrt(2 / c)                      # e^{P_h(c)}
    e2Pc = EPc ** 2
    rows = []
    for s in range(4):
        wsq = lambda k: (1 + iv.mpf(k) ** 2) ** s
        # V(c) in H^{s+1}: p1 modes cos(k th), q1 modes sin(k th) times e^{P_h(c)}
        V2 = sum((A[k] ** 2 * (1 + iv.mpf(k) ** 2) ** (s + 1) / 2 for k in ks), ZERO) + \
            sum(((EPc * Bq[k]) ** 2 * (1 + iv.mpf(k) ** 2) ** (s + 1) / 2 for k in ks), ZERO)
        # dlambda_th(c): sin(k th) coefficients -k A_k + [k = k0 +- 2] 2 c lam e^{2P_h(c)} e^{-P_h(a)} cos(k0 d)
        lc = {}
        for k in ks:
            val = -k * A[k]
            if abs(k - k0) == 2:
                val = val + 2 * c * LAM * e2Pc * ePa * iv.cos(k0 * d)
            lc[k] = val
        L2 = sum((lc[k] ** 2 * wsq(k) / 2 for k in ks), ZERO)
        nf = iv.sqrt(wsq(k0) / 2)
        rows.append(dict(s=s, V_c_first_order_upper=float(up(iv.sqrt(V2) / nf)),
                         dlambda_c_first_order_upper=float(up(iv.sqrt(L2) / nf)),
                         V_c_first_order_lower=float(down(iv.sqrt(iv.mpf(max(0.0, float(down(V2)))))) / float(up(nf))),
                         dlambda_c_first_order_lower=float(down(iv.sqrt(iv.mpf(max(0.0, float(down(L2)))))) / float(up(nf)))))
    return dict(k0=k0, NQ=NQ, per_unit="eps (readings over ||f||_{H^s}, divided by eps)",
                A_P=[[str(k), float(down(A[k])), float(up(A[k]))] for k in ks],
                B_Q=[[str(k), float(down(Bq[k])), float(up(Bq[k]))] for k in ks],
                quad_err=[[str(k), float(up(quad[k][0])), float(up(quad[k][1]))] for k in ks],
                bessel_err=[[str(k), float(up(Bc[k]))] for k in ks], levels=rows, wall_seconds=time.time() - t0,
                label="interval-certified first-order coefficients (midpoint sums in intervals, rigorous quadrature and "
                      "Bessel-Green remainders); the O(eps^2) remainder is separate")


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]), int(sys.argv[2])), indent=1))
