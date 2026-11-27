"""Route QB (wave C), step (ii): a rigorous upper bound on the gain of one explicit input at the frozen point
lam = 3/100, eps = 1e-4, d = pi/2 (configuration D), hence a rigorous LOWER bound on the true inverse constants C_s.

Input: f = (dP_t, e^P dQ_t)(a) = (0, w), w = sin(k0 th), k0 = 64 (pi-periodic transverse velocity; odd, so the momentum
constraint mean(dlambda_th(a)) = 0 holds exactly; V(a) = 0 by the fixed initial orbit).
Readings (norms of RESULTS section 2): R_s = ||V(c)||_{H^{s+1}} + ||dlambda_th(c)||_{H^s} + ||dlambda_th(a)||_{H^s}.
1. dlambda_th(a) = -2a w e^{P(a)} Q_th(a) = -2a eps e^{1/5} e^{eps h} (cos th + 2 lam cos 2th) w, exactly.
2. Frame variable Z = sqrt(t/c) V, Z(a) = 0, Z_t(a) = sqrt(a/c) f. The homogeneous reference gives Z_h = (0, z),
   z = sqrt(a/c) sin(k0 (t-a))/k0 w, with Z_h(c) = 0 exactly at d = pi/2 (k0 d = 32 pi). W = Z - Z_h solves
   L_h W = F(Z_h) + F(W), zero data, F = -2 om_t J Z_t + 2 om_th J Z_th - M_r Z, so
       E_s(W)(c) <= [B int_a^c ||F(Z_h)(tau)||_{H^s} dtau] exp(B K_s d),
   ||F(Z_h)||_{H^s} <= sqrt(a/c)||w||_{H^s} [2 a_t |cos k0(tau-a)| + 2 a_th |sin k0(tau-a)| + m_Mr |sin k0(tau-a)|/k0],
   a_t, a_th the B^s norms of om_t, om_th localized at |k| = k0 (linear part with r_j = (<k0+j>/<k0>)^s, remainder
   rho_s/(2a) in the full Wiener norm), m_Mr and K_s the B^s Wiener bounds (b1_constants.wiener_K). The integral is
   bounded by interval sums over 4000 sub-intervals.
3. V(c) = W(c): ||V(c)||_{H^{s+1}} <= d E_s(W)(c) (max_k <k>/q_k = d). dlambda_th(c) = -2c(<D_t V, U_th> + <U_t, D_th V>)(c)
   with D_t V(c) = Z_h,t(c) + W_t - W/(2c) + om_t J W; the leading term <Z_h,t(c), U_th(c)> = sqrt(a/c) w e^{P(c)} Q_th(c),
   and Q_th(c) = eps(cos d cos th + 2 lam cos 2d cos 2th) + rem = -2 lam eps cos 2th + rem at d = pi/2.
Every bound is outward-rounded mpmath.iv (40 digits) on certified H2C background bounds.
usage: python -B b1_qb_bracket.py CONTROL_JSON [K0] > out/qb_bracket_pi2_e1e-4.json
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
NSUB = 4000


def hs_sq(k, s):
    return (1 + iv.mpf(k) ** 2) ** s


def main(ctrl, k0=64):
    t0 = time.time()
    D = iv.pi / 2
    bg = LB.Bg(EPS, LAM, D, D, smax=3, mode_cls=Mode)
    e, L = bg.eps, bg.lam
    a = A_IV
    c = a + D
    Bh = iv.exp(iv.mpf(1) / 2)
    sa_c = iv.sqrt(a / c)
    res = dict(point=dict(lam="3/100", eps="1/10000", d="pi/2", configuration="D"), input=f"f = (0, sin({k0} th))",
               levels=[])
    p1c, dp1c = bg.m1.at(D)
    p2c, dp2c = bg.m2.at(D)
    for s in (0, 1, 2, 3):
        # ||w||_{H^s}^2 = <k0>^{2s}/2
        nw = iv.sqrt(hs_sq(k0, s) / 2)
        # 1. initial reading, exact up to the e^{eps h} factor
        g2 = (hs_sq(k0 + 1, s) + hs_sq(k0 - 1, s)) / 8 + L ** 2 * (hs_sq(k0 + 2, s) + hs_sq(k0 - 2, s)) / 2
        hB = wfun(s, 1) + L * wfun(s, 2)
        ehB = iv.exp(e * hB)                      # ||e^{eps h}||_{B^s} <= e^{eps ||h||_{B^s}}
        Ra = 2 * a * e * E5 * ehB * iv.sqrt(g2)
        # localized ratios
        r1 = max(float(up((iv.sqrt(hs_sq(k0 + 1, s)) / iv.sqrt(hs_sq(k0, s))))), 1.0)
        r2 = max(float(up((iv.sqrt(hs_sq(k0 + 2, s)) / iv.sqrt(hs_sq(k0, s))))), 1.0)
        r1, r2 = iv.mpf(r1), iv.mpf(r2)
        rho_s = bg.rho[s]
        Ks, m_om, m_Mr = BC.wiener_K(bg, s)
        # 2. Duhamel integral of the first-order forcing (interval Riemann upper sum)
        tot = ZERO
        hgt = D / NSUB
        for kk in range(NSUB):
            T = iv.mpf([(a + hgt * kk).a, (a + hgt * (kk + 1)).b])
            x = T - a
            q1, dq1 = iv.cos(x), iv.sin(x)
            q2, dq2 = iv.cos(2 * x), 2 * iv.sin(2 * x)
            EPh = E5 * iv.sqrt(2 / T)
            a_t = EPh * e * (abs(dq1) * r1 + L * abs(dq2) * r2) + rho_s / (2 * a)
            a_th = EPh * e * (abs(q1) * r1 + 2 * L * abs(q2) * r2) + rho_s / (2 * a)
            cs, sn = abs(iv.cos(k0 * x)), abs(iv.sin(k0 * x))
            fT = 2 * a_t * cs + 2 * a_th * sn + m_Mr * sn / k0
            tot += iv.mpf(up(fT)) * hgt
        I = Bh * sa_c * nw * tot
        EW = I * iv.exp(Bh * Ks * D)
        # 3. terminal readings
        RV = D * EW                                            # ||V(c)||_{H^{s+1}}
        EPc = E5 * iv.sqrt(2 / c)
        term1 = sa_c * nw * (EPc * e * 2 * L * r2 + rho_s / (2 * c) + EPc * e * abs(iv.cos(D)) * r1)
        Wc_B = c * e * (abs(p1c) * wfun(s, 1) + 2 * L * abs(p2c) * wfun(s, 2)) + rho_s / 2
        Yc_B = c * EPc * e * (abs(iv.cos(D)) * wfun(s, 1) + 2 * L * abs(iv.cos(2 * D)) * wfun(s, 2)) + rho_s / 2
        Uth_B = (Wc_B + Yc_B) / c
        Wnorm = D * EW                                         # ||W(c)||_{H^s} <= d ||q W||_{H^s}
        term2 = Uth_B * (EW + Wnorm / (2 * c) + m_om * Wnorm)
        Vc_B = iv.mpf(1) / 2 + c * e * (abs(dp1c) * wfun(s, 1) + L * abs(dp2c) * wfun(s, 2)) + rho_s / 2
        Xc_B = c * EPc * e * (abs(iv.sin(D)) * wfun(s, 1) + 2 * L * abs(iv.sin(2 * D)) * wfun(s, 2)) + rho_s / 2
        Ut_B = (Vc_B + Xc_B) / c
        term3 = Ut_B * (RV + m_om * Wnorm)
        Rc = 2 * c * (term1 + term2 + term3)
        Rtot = RV + Rc + Ra
        gain = Rtot / nw
        res["levels"].append(dict(
            s=s, norm_f_Hs=float(down(nw)), dlambda_a_upper=float(up(Ra)), duhamel_integral_upper=float(up(I)),
            E_W_c_upper=float(up(EW)), V_c_H_s_plus_1_upper=float(up(RV)), dlambda_c_upper=float(up(Rc)),
            dlambda_c_terms_upper=[float(up(2 * c * term1)), float(up(2 * c * term2)), float(up(2 * c * term3))],
            readings_sum_upper=float(up(Rtot)), gain_upper=float(up(gain)),
            gain_over_eps_upper=float(up(gain / e)), C_s_true_lower=float(down(1 / gain)),
            K_s_upper=float(up(Ks)), r1=float(up(r1)), r2=float(up(r2))))
    res["wall_seconds"] = time.time() - t0
    res["label"] = "interval-certified upper bound on the gain of one explicit input; C_s_true_lower is a rigorous lower " \
                   "bound on the best linear inverse constant at the frozen point (same norms, constraint subspace, V(a) = 0)"
    return res


if __name__ == "__main__":
    k0 = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    print(json.dumps(main(sys.argv[1], k0), indent=1))
