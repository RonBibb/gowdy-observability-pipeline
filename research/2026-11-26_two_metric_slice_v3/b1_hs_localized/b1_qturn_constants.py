"""Route B1, secondary target: the T-level chain at the v2 quarter turn (route 1's background, configuration A).

Configuration A reads V(c) and dlambda_th(c) only; route 1's flat reference (B = 2, G_s = 2 exp(2 K_s d), kappa_0 =
kappa_free - (G_0 - 2)) as in route 1's explicit_constants.py. With T_A(gamma) = q(D) Z^gamma(a) = -q(D) Z^r(a) =: Rho_A:
    ||Rho_A||_{H^m} <= G_m E_m R_m,   g_m = G_m E_m / khat_m  (gamma-form level-m bound, khat_0 = kappa_0),
    C_s <= sqrt(c/a) G_s (g_s + Leib_s + E_s),  Leib_s = (sum_i C(s,i)(sum_{j>=1} C(i,j) N^(j) g_{i-j})^2)^{1/2},
    E_s = [qmax + M_s(Phi)(M_s(U_t) + M_s(omega_th U_t)) + 1/(2c) + M_s(omega_t),  M_s(Phi)/(2c)],  qmax = max(1, 1/d).
Certified (interval): G_s, kappa_0, E_s, N^(j); conditional: khat_s for s >= 1 (finite-band values, flat reference).
usage: python -B b1_qturn_constants.py EPS KG1,KG2,KG3 > out/qturn_chain_e<..>.json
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
from h2c_lib import ZERO, iv, up, down  # noqa: E402
import explicit_constants as R1  # noqa: E402
from h2_homog import Mode  # noqa: E402
import b1_constants as BC  # noqa: E402


def main(eps_q, khat_band):
    t0 = time.time()
    r1 = R1.Background(1, 2, Fraction(1, 5), Fraction(eps_q), "quarter")
    lin = r1.linear_constants(3)
    kfree = iv.mpf(lin["kappa_free_lower"])
    D = r1.d
    bg = LB.Bg(eps_q, 0, D, D, smax=3, mode_cls=Mode)
    e = bg.eps
    U, Omt, Omth = [], [], []
    for j in range(4):
        q = bg.at_c(j)
        U.append(q["U"])
        Omt.append(q["Om_t"])
        Omth.append(q["Om_th"])
    WU = [sum((math.comb(r, q) * Omth[q] * U[r - q] for q in range(r + 1)), ZERO) for r in range(4)]
    rho_val = bg.rho[0] / (2 * bg.c1 * bg.eps)
    ph, phl2 = BC.phi_jets(bg, rho_val, nsub=1, nbox=1024)
    Phi = [x / e for x in ph]
    PhiL2 = [x / e for x in phl2]
    tb = LB.terminal_bounds(bg, rho_val, nsub=1, nbox=1024)
    N = [iv.mpf(1)] + list(tb["nu"])
    qmax = iv.mpf(max(1.0, float(up(1 / D))))
    c1, c2 = bg.c1, bg.c2
    sc = iv.sqrt(c2 / 2)
    G, E, rows = [], [], []
    for s in range(4):
        L = r1.level0_sup() if s == 0 else r1.level(s)
        Gs = 2 * iv.exp(2 * L["K"] * D)
        MPhi = BC.leibniz_mult_sob(Phi, PhiL2, s)
        Es = [qmax + MPhi * (BC.leibniz_mult(U, s) + BC.leibniz_mult(WU, s)) + 1 / (2 * c1) + BC.leibniz_mult(Omt, s),
              MPhi / (2 * c1)]
        G.append(Gs)
        E.append(Es)
        rows.append(dict(s=s, G_s_upper=float(up(Gs)), M_Phi_upper=float(up(MPhi)), E_s_upper=[float(up(x)) for x in Es]))
    kap0 = kfree - (G[0] - 2)
    kh = [kap0] + [iv.mpf(x) for x in khat_band]
    g, C = [], []
    for s in range(4):
        gs = [G[s] * E[s][t] / kh[s] for t in range(2)]
        g.append(gs)
        per = []
        for t in range(2):
            tot = ZERO
            for i in range(s + 1):
                inner = sum((math.comb(i, j) * N[j] * g[i - j][t] for j in range(1, i + 1)), ZERO)
                tot += math.comb(s, i) * inner ** 2
            per.append(sc * G[s] * (gs[t] + iv.sqrt(tot) + E[s][t]))
        C.append(max(float(up(x)) for x in per))
    route1 = [L_["C_m_upper"] for L_ in lin["levels"]]
    return dict(eps=str(eps_q), d="pi/4", lam=0, config="A", kappa0_lower=float(down(kap0)), khat_used=khat_band,
                N_nu_c_upper=[float(up(x)) for x in tb["nu"]], sup_Phi_tilde=[float(up(x)) for x in ph], rows=rows,
                C_s_conditional_upper=C, C3_over_C0=C[3] / C[0], route1_C=route1, route1_C3_over_C0=route1[3] / route1[0],
                label="conditional on the finite-band khat_s (s >= 1); every other input interval-certified",
                wall_seconds=time.time() - t0)


if __name__ == "__main__":
    print(json.dumps(main(Fraction(sys.argv[1]), [float(x) for x in sys.argv[2].split(",")]), indent=1))
