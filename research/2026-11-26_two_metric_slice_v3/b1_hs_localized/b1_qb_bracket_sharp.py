"""Route QB (wave C), step (ii) sharpened: rigorous upper bound on the gain of f = (0, sin k0 th) at the frozen point,
using the explicit first-order readings (b1_qb_first_order.py) and a rigorous bound on the O(eps^2) remainder.

Frame form (H2C section 2): Z = Z_h + eps Z_1 + R_2 with Z_h the homogeneous solution (Z_h(c) = 0), eps Z_1 the exact
first-order Taylor coefficient (whose readings are computed in b1_qb_first_order.py), and R_2 solving
  L R_2 = -(L - L_h - eps L')Z_h - (L - L_h)(eps Z_1),  zero data at a,
so  E_s(R_2)(c) <= G_s d [c2_s E_s(Z_h) + K_s sup E_s(W)] exp(G_s K_s d),   W = Z - Z_h = eps Z_1 + R_2,
c2_s = 2 rho_s/a + d m2_s (second-order parts of omega and M0 - M_h in B^s: Riemann remainders and quadratic terms),
sup E_s(W) from b1_qb_bracket.py. Readings:
  ||V(c)||_{H^{s+1}} <= eps V1 ||f|| + d E_s(R_2)(c),
  ||dlambda_th(c)||_{H^s} <= eps L1 ||f|| + |B(eps U_1, eps Z_1)| + |B(U_r, Z_h + eps Z_1)| + |B(U, R_2)|,
B(U, Z) = -2c(<Z_t - Z/(2c) + om_t J Z, U_th> + <U_t, Z_th + om_th J Z>)(c), bounded with B^s norms;
dlambda_th(a) exact (b1_qb_bracket.py). Every bound is outward-rounded mpmath.iv.
usage: python -B b1_qb_bracket_sharp.py FIRST_ORDER_JSON BRACKET_JSON > out/qb_bracket_sharp_k64.json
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
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import A_IV, E5, EP0, ZERO, iv, ivq, up, down, w as wfun  # noqa: E402
from h2_homog import Mode  # noqa: E402
import b1_constants as BC  # noqa: E402

LAM = Fraction(3, 100)
EPS = Fraction(1, 10000)


def U(x):
    return iv.mpf(math.nextafter(float(x), math.inf))


def main(fo_json, br_json):
    t0 = time.time()
    FO = json.load(open(fo_json))
    BR = json.load(open(br_json))
    D = iv.pi / 2
    bg = LB.Bg(EPS, LAM, D, D, smax=3, mode_cls=Mode)
    e, L = bg.eps, bg.lam
    a = A_IV
    c = a + D
    Bh = iv.exp(iv.mpf(1) / 2)
    sa_c = iv.sqrt(a / c)
    p1c, dp1c = bg.m1.at(D)
    p2c, dp2c = bg.m2.at(D)
    EPc = E5 * iv.sqrt(2 / c)
    out = []
    for s in range(4):
        fo = FO["levels"][s]
        br = BR["levels"][s]
        nw = iv.mpf(br["norm_f_Hs"])                    # ||f||_{H^s} (lower end; used as a divisor only through ratios)
        nw_up = U(br["norm_f_Hs"] * (1 + 1e-12))
        rho_s = bg.rho[s]
        Ks, m_om, m_Mr = BC.wiener_K(bg, s)
        Gs = Bh * iv.exp(Bh * D * Ks)
        S = LB.lin_sum(s, L)
        vbar = e * bg.c2 * S + rho_s / 2
        xbar = e * EP0 * iv.sqrt(bg.c2) * S + rho_s / 2
        # second-order parts of M0 - M_h (entries of sigma J + S minus their linear parts), B^s, over t^2 >= a^2
        sig2 = rho_s / 4 + 2 * vbar * xbar
        S12_2 = rho_s / 4 + 2 * vbar * xbar
        S22_2 = rho_s / 2 + 2 * vbar ** 2 + 2 * xbar ** 2
        S11_2 = 4 * xbar ** 2
        m2 = iv.sqrt(S11_2 ** 2 + (S12_2 + sig2) ** 2 + (S12_2 + sig2) ** 2 + S22_2 ** 2) / a ** 2
        c2s = 2 * rho_s / a + D * m2
        EZh = sa_c * nw_up                               # E_s(Z_h) (flat transverse wave: conserved)
        EW = U(br["E_W_c_upper"])                        # sup_t E_s(W) (the bound is cumulative in t)
        ER2 = Gs * D * (c2s * EZh + Ks * EW) * iv.exp(Gs * Ks * D)
        # V(c)
        V1 = U(fo["V_c_first_order_upper"]) * e * nw_up
        RV = V1 + D * ER2
        # dlambda_th(c)
        L1 = U(fo["dlambda_c_first_order_upper"]) * e * nw_up
        # B^s norms at c: first-order parts U_1 and remainders U_r
        Wlin = c * e * (abs(p1c) * wfun(s, 1) + 2 * L * abs(p2c) * wfun(s, 2))
        Ylin = c * EPc * e * (abs(iv.cos(D)) * wfun(s, 1) + 2 * L * abs(iv.cos(2 * D)) * wfun(s, 2))
        vlin = c * e * (abs(dp1c) * wfun(s, 1) + L * abs(dp2c) * wfun(s, 2))
        Xlin = c * EPc * e * (abs(iv.sin(D)) * wfun(s, 1) + 2 * L * abs(iv.sin(2 * D)) * wfun(s, 2))
        Uth1 = (Wlin + Ylin) / c
        Ut1 = (vlin + Xlin) / c
        Ur = 2 * (rho_s / 2) / c                          # remainders of (W, Y) and (V - 1/2, X), over c
        Uth_full = Uth1 + Ur
        Ut_full = (iv.mpf(1) / 2) / c + Ut1 + Ur
        om_full = m_om
        EZ1 = EW + ER2                                   # E_s(eps Z_1) <= E_s(W) + E_s(R_2)

        def Bnorm(Uth, Ut, E_):
            return 2 * c * (Uth * (E_ + D * E_ / (2 * c) + om_full * D * E_) + Ut * (D * E_ + om_full * D * E_))

        rem1 = Bnorm(Uth1, Ut1, EZ1)                     # B(eps U_1, eps Z_1)
        rem2 = Bnorm(Ur, Ur, EZh + EZ1)                  # B(U_r, Z_h + eps Z_1)
        rem3 = Bnorm(Uth_full, Ut_full, ER2)             # B(U, R_2)
        Rc = L1 + rem1 + rem2 + rem3
        Ra = U(br["dlambda_a_upper"])
        Rtot = RV + Rc + Ra
        gain = Rtot / nw
        out.append(dict(s=s, V1_upper=float(up(V1 / nw / e)), L1_upper=float(up(L1 / nw / e)),
                        E_R2_upper=float(up(ER2)), R2_over_eps=float(up(ER2 / nw / e)),
                        dlambda_c_remainders_over_eps=[float(up(x / nw / e)) for x in (rem1, rem2, rem3)],
                        V_c_upper_over_eps=float(up(RV / nw / e)), dlambda_c_upper_over_eps=float(up(Rc / nw / e)),
                        dlambda_a_upper_over_eps=float(up(Ra / nw / e)), gain_over_eps_upper=float(up(gain / e)),
                        C_s_true_lower=float(down(1 / gain))))
    return dict(point=dict(lam="3/100", eps="1/10000", d="pi/2", configuration="D"), input="f = (0, sin(64 th))",
                first_order_json=fo_json, bracket_json=br_json, levels=out, wall_seconds=time.time() - t0,
                label="interval-certified upper bound on the gain of one explicit input (first order explicit, "
                      "O(eps^2) remainder bounded); C_s_true_lower is a rigorous lower bound on the best inverse constant")


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2]), indent=1))
