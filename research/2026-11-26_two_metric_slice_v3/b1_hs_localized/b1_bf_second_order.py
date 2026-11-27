"""Route B1F (wave D): explicit second-order background at c and a bound on the remainder beyond second order, at the
frozen point lam = 3/100, eps = 1e-4, d = pi/2.

Gowdy equations (areal gauge): P_tt + P_t/t - P_thth = e^{2P}(Q_t^2 - Q_th^2), Q_tt + Q_t/t - Q_thth = -2(P_t Q_t - P_th Q_th).
H2C's data at a = 2: P = 1/5 + eps h, P_t = -1/(2a), Q = eps htil, Q_t = 0, h = cos th + lam cos 2th, htil = sin th + lam sin 2th.
Expansion P = P_h + eps P_1 + eps^2 P_2 + ..., Q = eps Q_1 + eps^2 Q_2 + ..., P_h = 1/5 - log(t/2)/2, x = t - a,
P_1 = p1 cos th + lam p2 cos 2th (p_k = Mode(k, 1, 0)), Q_1 = cos x sin th + lam cos 2x sin 2th. Second order, zero data:
  P_2,tt + P_2,t/t - P_2,thth = e^{2P_h}(Q_1,t^2 - Q_1,th^2) = (2 e^{2/5}/t) sum_m cP_m(x) cos m th,
      cP_1 = -2 lam cos 3x, cP_2 = -1/2, cP_3 = -2 lam cos x, cP_4 = -2 lam^2 (mode 0 is not needed);
  Q_2,tt - Q_2,thth = -2 (P_1,t Q_1,t - P_1,th Q_1,th) = -2 sum_m D_m(x) sin m th,
      D_1 = lam(-p1' sin 2x + p2' sin x/2 - p1 cos 2x + p2 cos x), D_2 = (-p1' sin x + p1 cos x)/2,
      D_3 = lam(-p1' sin 2x - p2' sin x/2 + p1 cos 2x + p2 cos x), D_4 = lam^2 (-p2' sin 2x + 2 p2 cos 2x);
  P_2,m(c) = int_a^c (tau/a) [u_m(tau) w_m(c) - w_m(tau) u_m(c)] (2 e^{2/5}/tau) cP_m(tau - a) dtau,
      u_m = Mode(m, 1, 0), w_m = Mode(m, 0, 1) (Wronskian a/t);
  Q_2,m(c) = int_a^c sin(m(c - tau))/m (-2 D_m(tau - a)) dtau,
by interval Riemann sums (every sub-interval evaluated as an interval: an enclosure without derivative bounds).
Tangent: U_th(c)/eps = V0 + eps V2 + R3/eps, V2 = (P_2,th, e^{P_h(c)} (Q_2,th + P_1 Q_1,th))(c).
Remainder beyond second order in the Riemann variables of route 1 and H2C (a+- = (V - 1/2) +- W, b+- = X +- Y, transport
at speed +-1, linear part of norm 1/t, quadratic part Q): with rho = Z - Z_h - eps Z_1 = eps^2 Z_2 + rho_2,
  d rho_2 = DF rho_2 + 2 eps Q(Z_1, rho) + Q(rho, rho),  ||2 eps Q(Z_1, rho)|| <= eps F1 ||rho||, ||Q(rho, rho)|| <= F2 ||rho||^2,
and H2C's ||rho||_{B^m} <= eps^2 r*_m on [a, c], so
  ||rho_2(c)||_{B^m} <= eps^3 r2_m,  r2_m = [r2a_m + (F1 r*_m + F2 eps r*_m^2) log(c/a)] (c/a),
  r2a_m = 2 a e^{1/5} S_m (e^{eps wh_m} - 1 - eps wh_m)/eps^2  (Y(a) = a e^{1/5} e^{eps h} eps htil' beyond second order),
S_m = w_m(1) + 2 lam w_m(2), wh_m = w_m(1) + lam w_m(2), F1 = 2 Bb + Ba, Ba = c S_m, Bb = e^{p0} sqrt(c) S_m, F2 = 1/2
(rstar_two's constants). Each component of R3/eps then has |d^j| <= eps^2 r2_j/(2c) (W, Y are half sums of the a+-, b+-).
usage: python -B b1_bf_second_order.py NQ > out/bf_second_order_pi2.json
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

import h2c_lib as LB  # noqa: E402
from h2c_lib import A_IV, E5, EP0, ZERO, iv, ivq, up, down, w as wfun  # noqa: E402
from h2_homog import Mode  # noqa: E402

LAMQ = Fraction(3, 100)
EPSQ = Fraction(1, 10000)


def iv_list(x):
    return [float(down(x)), float(up(x))]


def main(NQ):
    t0 = time.time()
    a = A_IV
    D = iv.pi / 2
    c = a + D
    L = ivq(LAMQ)
    e = ivq(EPSQ)
    jmax = int((float(D.b) + 0.5) // 0.25) + 1
    p = {k: Mode(k, 1, 0, jmax) for k in (1, 2)}
    u = {m: Mode(m, 1, 0, jmax) for m in (1, 2, 3, 4)}
    wv = {m: Mode(m, 0, 1, jmax) for m in (1, 2, 3, 4)}
    uc = {m: u[m].at(D)[0] for m in u}
    wc = {m: wv[m].at(D)[0] for m in wv}
    e25 = iv.exp(ivq(Fraction(2, 5)))
    P2 = {m: ZERO for m in (1, 2, 3, 4)}
    Q2 = {m: ZERO for m in (1, 2, 3, 4)}
    h = D / NQ
    for j in range(NQ):
        X = iv.mpf([(h * j).a, (h * (j + 1)).b])
        T = a + X
        p1, dp1 = p[1].at(X)
        p2, dp2 = p[2].at(X)
        sx, cx = iv.sin(X), iv.cos(X)
        s2x, c2x = iv.sin(2 * X), iv.cos(2 * X)
        c3x = iv.cos(3 * X)
        cP = {1: -2 * L * c3x, 2: -iv.mpf(1) / 2, 3: -2 * L * cx, 4: -2 * L ** 2}
        Dm = {1: L * (-dp1 * s2x + dp2 * sx / 2 - p1 * c2x + p2 * cx),
              2: (-dp1 * sx + p1 * cx) / 2,
              3: L * (-dp1 * s2x - dp2 * sx / 2 + p1 * c2x + p2 * cx),
              4: L ** 2 * (-dp2 * s2x + 2 * p2 * c2x)}
        src = 2 * e25 / T
        for m in (1, 2, 3, 4):
            um, _ = u[m].at(X)
            wm, _ = wv[m].at(X)
            G = (T / a) * (um * wc[m] - wm * uc[m])
            P2[m] += G * src * cP[m] * h
            Q2[m] += iv.sin(m * (c - T)) / m * (-2 * Dm[m]) * h
    # remainder beyond second order (H2C's B^m bootstrap constants at the point)
    bg = LB.Bg(EPSQ, LAMQ, D, D, smax=3, mode_cls=Mode)
    c2 = bg.c2
    lg = iv.log(c2 / a)
    r2 = {}
    for m in range(0, 4):
        S = LB.lin_sum(m, L)
        wh = wfun(m, 1) + L * wfun(m, 2)
        Ba = c2 * S
        Bb = EP0 * iv.sqrt(c2) * S
        F1 = 2 * Bb + Ba
        F2 = iv.mpf(1) / 2
        rs = bg.rs[m]
        x = e * wh
        ex3 = iv.exp(x) - 1 - x                         # e^x - 1 - x >= 0, enclosed directly (x is tiny but exact)
        r2a = 2 * a * E5 * S * ex3 / e ** 2
        r2[m] = dict(r2a=r2a, F1=F1, rstar=rs, r2=(r2a + (F1 * rs + F2 * e * rs ** 2) * lg) * (c2 / a))
    box = {m: e ** 2 * r2[m]["r2"] / (2 * c) for m in r2}     # |d^j R3_i/eps| <= box[j]
    p1c, dp1c = p[1].at(D)
    p2c, dp2c = p[2].at(D)
    return dict(point=dict(lam="3/100", eps="1/10000", d="pi/2", a="2"), NQ=NQ,
                P2_cos_coefficients_at_c={str(m): iv_list(P2[m]) for m in P2},
                Q2_sin_coefficients_at_c={str(m): iv_list(Q2[m]) for m in Q2},
                p1_c=iv_list(p1c), p2_c=iv_list(p2c), dp1_c=iv_list(dp1c), dp2_c=iv_list(dp2c),
                remainder_beyond_second_order={str(m): dict(r2a=float(up(r2[m]["r2a"])), F1=float(up(r2[m]["F1"])),
                                                            rstar=float(up(r2[m]["rstar"])), r2=float(up(r2[m]["r2"])),
                                                            rho2_over_eps3=float(up(r2[m]["r2"])),
                                                            box_jet_bound_V_units=float(up(box[m])))
                                               for m in r2},
                second_order_remainder_H2C_box_V_units={str(m): float(up(bg.rho[m] / (2 * bg.c1 * e))) for m in range(1, 4)},
                wall_seconds=time.time() - t0,
                label="interval-certified (outward-rounded mpmath.iv; interval Riemann sums; H2C's B^m bootstrap)")


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1])), indent=1))
