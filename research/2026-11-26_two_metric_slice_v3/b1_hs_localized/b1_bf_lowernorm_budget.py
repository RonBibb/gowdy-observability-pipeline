"""Route B1F (wave D): signed error budget of the lower-norm localization route (Codex's item 1) at the frozen point
lam = 3/100, eps = 1e-4, d = pi/2, from existing estimates only (no sweep).

Map: A f = (V(c), dlambda_th(c), dlambda_th(a)), f in H^s (unrestricted complex input space), output RSS of the
(H^{s+1}, H^s, H^s) norms; rectangular block map in the Fourier index. B = A0 + eps A1 (A0 diagonal: homogeneous
propagators; A1 bands r = +-1, +-2: the first-order couplings), delta >= ||A - B|| (the O(eps^2) remainder).
Localization (squared partition phi_j(k) = cos(pi (k - jN)/(2N)) on |k - jN| <= N, sum phi_j^2 = 1,
sum phi_j'^2 = (pi/2N)^2): nu(B) >= inf_j nu(B on supp phi_j, all output rows reached) - (pi/2N) sum_r |r| ||B_r||_inf,
and nu(A) >= nu(B) - delta. Floor needed: 1.17e-10 (fivefold improvement of C_3 = 4.276e10).
Entries of the budget, per s:
  floor estimates: finite-band minima sigma/eps (numerically observed; h2c_hs_gains K = 32..128, wave B K = 256);
  delta (full B^s norms, general input with ||f||_{H^s} = 1): the remainder chain of b1_qb_packet_cert.py with the
     forcing of the first-order deviation in full norms (a_t = a_th = m_om) and E(Z_h) <= e^{1/2} sqrt(a/c);
  delta_loc: the same with the localized weight (1 + |j|/30)^s (inputs with |k| >= 32; b1_qb_packet_loc.py);
  band norms of eps A1 (estimate): dlambda_th(a) couplings exact (Q input: 2 a e^{1/5}/2 at r = +-1, 2 a e^{1/5} lam
     at r = +-2; P input: 2a/2, 2a lam), terminal couplings from the first-order code at k = 64 (0.39 per band at
     r = +-1, 0.147 at r = +-2), times the largest weight ratio max_k (<k+r>/<k>)^s (2^{s/2}, 5^{s/2}).
usage: python -B b1_bf_lowernorm_budget.py > out/bf_lowernorm_budget.json
"""
import json
import math
import os
import sys
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)
sys.path.insert(0, os.path.join(H2C, "inputs"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import A_IV, E5, EP0, ZERO, iv, ivq, up, w as wfun  # noqa: E402
from h2_homog import Mode  # noqa: E402
import b1_constants as BC  # noqa: E402

LAMQ = Fraction(3, 100)
EPSQ = Fraction(1, 10000)


def main():
    a, D = A_IV, iv.pi / 2
    c = a + D
    L, e = ivq(LAMQ), ivq(EPSQ)
    bg = LB.Bg(EPSQ, LAMQ, D, D, smax=3, mode_cls=Mode)
    Bh = iv.exp(iv.mpf(1) / 2)
    sa_c = iv.sqrt(a / c)
    EPc = E5 * iv.sqrt(2 / c)
    p1c, dp1c = bg.m1.at(D)
    p2c, dp2c = bg.m2.at(D)
    floors = {}
    for K, f in ((32, os.path.join(H2C, "out", "hs_gains_e1e-4_K32_pi2.json")),
                 (64, os.path.join(H2C, "out", "hs_gains_e1e-4_K64_pi2.json")),
                 (128, os.path.join(H2C, "out", "hs_gains_e1e-4_K128_pi2.json")),
                 (256, os.path.join(HERE, "out", "hs_gains_e1e-4_K256_pi2.json"))):
        floors[K] = [lv["sigma_min_over_eps"] for lv in json.load(open(f))["levels"]]
    out = []
    for s in range(4):
        rho_s = bg.rho[s]
        Ks, m_om, m_Mr = BC.wiener_K(bg, s)
        Gs = Bh * iv.exp(Bh * D * Ks)

        def chain(m_om_x, m_Mr_x, K_x, S_x, rho_x, at_x, EZh):
            vb = e * bg.c2 * S_x + rho_x / 2
            xb = e * EP0 * iv.sqrt(bg.c2) * S_x + rho_x / 2
            sg2 = rho_x / 4 + 2 * vb * xb
            S22 = rho_x / 2 + 2 * vb ** 2 + 2 * xb ** 2
            S11 = 4 * xb ** 2
            c2 = 2 * rho_x / a + D * iv.sqrt(S11 ** 2 + 2 * (2 * sg2) ** 2 + S22 ** 2) / a ** 2
            EW = Bh * D * (4 * at_x + m_Mr_x) * EZh * iv.exp(Bh * Ks * D)
            ER2 = Gs * D * (c2 * EZh + K_x * EW) * iv.exp(Gs * K_x * D)
            EZ1 = EW + ER2

            def Bn(Uth, Ut, E_, mom):
                return 2 * c * (Uth * (E_ + D * E_ / (2 * c) + mom * D * E_) + Ut * (D * E_ + mom * D * E_))

            return c2, EW, ER2, EZ1, Bn

        # full norms
        S = LB.lin_sum(s, L)
        EZh = Bh * sa_c
        c2, EW, ER2, EZ1, Bn = chain(m_om, m_Mr, Ks, S, rho_s, m_om, EZh)
        Uth1 = (c * e * (abs(p1c) * wfun(s, 1) + 2 * L * abs(p2c) * wfun(s, 2))
                + c * EPc * e * (abs(iv.cos(D)) * wfun(s, 1) + 2 * L * abs(iv.cos(2 * D)) * wfun(s, 2))) / c
        Ut1 = (c * e * (abs(dp1c) * wfun(s, 1) + L * abs(dp2c) * wfun(s, 2))
               + c * EPc * e * (abs(iv.sin(D)) * wfun(s, 1) + 2 * L * abs(iv.sin(2 * D)) * wfun(s, 2))) / c
        Ur = rho_s / c
        rems = [Bn(Uth1, Ut1, EZ1, m_om), Bn(Ur, Ur, EZh + EZ1, m_om),
                Bn(Uth1 + Ur, iv.mpf(1) / 2 / c + Ut1 + Ur, ER2, m_om)]
        wh = wfun(s, 1) + L * wfun(s, 2)
        RA2 = 2 * a * E5 * e * S * (iv.exp(e * wh) - 1)          # O(eps^2) part of dlambda_th(a)
        RV = D * ER2
        RC = sum(rems, ZERO)
        delta_rss = iv.sqrt(RV ** 2 + RC ** 2 + RA2 ** 2)
        # band norms of eps A1 (estimates), sup over k with the weight ratios
        r1w, r2w = iv.mpf(2) ** (iv.mpf(s) / 2), iv.mpf(5) ** (iv.mpf(s) / 2)
        bQ1 = iv.sqrt((a * E5) ** 2 + 2 * iv.mpf(0.39) ** 2)
        bQ2 = iv.sqrt((2 * a * E5 * L) ** 2 + iv.mpf(0.147) ** 2 * 2)
        band = 2 * (bQ1 * r1w) + 2 * 2 * (bQ2 * r2w)
        floor_est = min(floors[128][s], floors[256][s])
        N_needed = iv.pi / 2 * band / (iv.mpf(0.1) * floor_est)
        out.append(dict(
            s=s, floor_estimates_over_eps={str(K): floors[K][s] for K in floors},
            delta_full_over_eps=dict(V=float(up(RV / e)), dlambda_c=[float(up(x / e)) for x in rems],
                                     dlambda_a=float(up(RA2 / e)), rss=float(up(delta_rss / e))),
            first_order_deviation_EW_over_eps=float(up(EW / e)), R2_over_eps=float(up(ER2 / e)), c2_full=float(up(c2)),
            band_sum_r_abs_r_norm_over_eps_estimate=float(up(band)),
            eps_loc_over_eps_times_N=float(up(iv.pi / 2 * band)),
            N_for_eps_loc_le_tenth_of_floor=float(up(N_needed)),
            signed_margin_full_over_eps_at_that_N=floor_est - 0.1 * floor_est - float(up(delta_rss / e)),
            delta_ratio_to_floor=float(up(delta_rss / e)) / floor_est))
    return dict(point=dict(lam="3/100", eps="1/10000", d="pi/2", configuration="D"), target_floor=1.17e-10,
                far_window_threshold=dict(note="window operators approach a 4-periodic limit operator; the largest "
                                               "non-eps deviation is the Bessel correction of the P-modes, "
                                               "<k>|e_k| <= 0.0575/k, below 0.1 x floor (3.6e-6) for k >= 1.6e4",
                                          K_far=16000),
                levels=out,
                label="desk budget from existing estimates: delta, eps_loc coefficients interval-evaluated from H2C's "
                      "constants; floors numerically observed; band norms estimated from the first-order code at k = 64")


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
