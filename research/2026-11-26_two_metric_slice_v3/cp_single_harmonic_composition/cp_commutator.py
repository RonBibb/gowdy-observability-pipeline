"""Route CP: validated A_j (j = 1, 2, 3) for Codex's commutator estimate and the induction to b_3, at the exact
single-harmonic half turn (route 1's background, lam = 0, d = pi/2), eps = 3e-4 and 1e-4 (NOTES.md 21:59Z).

Augmented linearized state y = (da+, da-, db+, db-, dP, dQ): d_t y + Lam d_th y = (M/t) y, Lam = diag(1,-1,1,-1,0,0).
M = M0(t) + Me(t, th):
  M0: a+- rows (1/2, -1/2 | -1/2, 1/2) on (da+, da-); b+- rows 1/2 diagonal; dP row (-1/2, -1/2) on (da+, da-);
      dQ row -e^{-P_h(t)}(1/2, 1/2) on (db+, db-).  ||M0|| = max(1, (1/4 + e^{-2P_h}/2)^{1/2}) = 1.
  Me: a+- rows (-X + Y, -X - Y) on (db+, db-); b+ row X - Y on da+, v + W on db-; b- row X + Y on da-, v - W on db+;
      dQ row -(e^{-P} - e^{-P_h})/2 on db+ and db-, e^{-P} X on dP.  (v = V - 1/2; cp_ident_check.py, I1, I2.)
Terminal rows C (at c): dP; dW/c = (da+ - da-)/(2c); e^{P} dQ; dY/c + e^P P_th dQ - e^P Q_th dP
  = (db+ - db-)/(2c) + (e^P W/c) dQ - (Y/c) dP; dlambda_th = [(W + 1/2 + v) da+ + (W - 1/2 - v) da- + (Y + X) db+
  + (Y - X) db-]/c.  Initial row C_a h = -2 (W_a h_1 + Y_a h_2).  (cp_ident_check.py, I3, I4.)
Bounds (all outward-rounded intervals; every background sup or B^m norm from h2c_lib.Bg at lam = 0, d = pi/2, which
is route 1's bootstrap at lam = 0):
  ||D^l B(t)|| <= Phi_l / t, Phi_l = Frobenius of the entrywise sup bounds of D^l Me (l >= 1; D^l M0 = 0);
  G(c,t) <= (c/t)^{1 + m_0}, m_0 = Frobenius of the entrywise sups of Me;
  E_m(t) <= sqrt2 a (t/a)^{1 + m_m}, m_m = Frobenius of the entrywise B^m norms of Me (H^m energy, transport isometric);
  int_a^c G(c,t) (Phi_l/t) E_m(t) dt <= Phi_l sqrt2 a (c/a)^{1 + max(m_0, m_m)} log(c/a);
  ||C||_inf <= 1 + Frobenius(C_e sups); ||D^l C||_inf <= Frobenius(D^l C_e sups); ||D^l C_a|| <= 2 (sup|D^l W_a|^2 +
  sup|D^l Y_a|^2)^{1/2}, W_a = -2 eps sin th, Y_a = 2 e^{1/5} eps e^{eps cos th} cos th.
A_j = ||C|| sum_l C(j,l) [int ...] + sum_l C(j,l) ||D^l C|| E_{j-l}(c) + sum_l C(j,l) ||D^l C_a||.
Induction (stacked L^2 reading norm; RS's order-zero floor b_0 for every input):
  C_0 = 1/b_0, C_j = [1 + (sum_{i=1}^j C(j,i) A_i^2 C_{i-1}^2)^{1/2}] / b_0, b_j = 1/C_j.

usage: python -B cp_commutator.py > out/commutator.json
"""
import json
import math
import platform
import sys
import time
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import iv, ivq, up, down, w, EP0, E5, A_IV  # noqa: E402
from h2_homog import Mode  # noqa: E402

B0 = {Fraction(3, 10000): Fraction(37023, 10000), Fraction(1, 10000): Fraction(39460, 10000)}   # RS order 0, x eps^2
B1_RS = {Fraction(3, 10000): Fraction(16476, 10000), Fraction(1, 10000): Fraction(30696, 10000)}  # RS order 1
B0_S = {Fraction(3, 10000): Fraction(15083, 10000), Fraction(1, 10000): Fraction(17697, 10000)}   # S order 0
PHI3 = {Fraction(3, 10000): iv.mpf("1136.013342322958"), Fraction(1, 10000): iv.mpf("1120.768879869106")}  # cp_radius


def frob(xs):
    return iv.sqrt(sum((x ** 2 for x in xs), iv.mpf(0)))


def run(eps_q):
    D = iv.pi / 2
    bg = LB.Bg(eps_q, 0, D, D, smax=3, mode_cls=Mode)
    e = bg.eps
    a, c = A_IV, bg.c2
    lg = iv.log(c / a)
    ePh_c = iv.exp(bg.PHc)                  # e^{P_h(c)}
    emPh_max = iv.exp(-bg.PHc)              # e^{-P_h(t)} <= e^{-P_h(c)} on [a, c]
    out = dict(eps=str(eps_q))
    # slab sups of D^l (v, W) <= v_l, (X, Y) <= x_l; B^m norms vB_m, xB_m; Ptil_m bounds ||P - P_h||_{B^m}
    sup_v = [bg.slab_sup(l)[0] for l in range(4)]
    sup_x = [bg.slab_sup(l)[1] for l in range(4)]
    vB = [e * bg.c2 * w(m, 1) + bg.rho[m] / 2 for m in range(4)]
    xB = [e * EP0 * iv.sqrt(bg.c2) * w(m, 1) + bg.rho[m] / 2 for m in range(4)]
    Pt = [e * w(m, 1) + lg * bg.rho[m] / 2 for m in range(4)]

    def Me_entries(vv, xx, pt, xb):
        # entrywise bounds of Me: given bounds for (v, W) -> vv, (X, Y) -> xx, ||P - P_h|| -> pt, X (for e^{-P}X) -> xb
        return [2 * xx, 2 * xx, 2 * xx, 2 * xx,            # a+, a- rows
                2 * xx, 2 * vv, 2 * xx, 2 * vv,            # b+, b- rows
                emPh_max * (iv.exp(pt) - 1) / 2, emPh_max * (iv.exp(pt) - 1) / 2, emPh_max * iv.exp(pt) * xb]
    m0 = frob(Me_entries(sup_v[0], sup_x[0], Pt[0], xB[0]))
    mm = [frob(Me_entries(vB[m], xB[m], Pt[m], xB[m])) for m in range(4)]
    Phi = [None] + [frob(Me_entries(sup_v[l], sup_x[l], Pt[l], xB[l])) for l in range(1, 4)]
    E_c = [iv.sqrt(2) * a * (c / a) ** (1 + mm[m]) for m in range(4)]
    intfac = [iv.sqrt(2) * a * (c / a) ** (1 + iv.mpf(max(m0.b, mm[m].b))) * lg for m in range(4)]
    # terminal observation matrix: th-dependent entries at c
    q = [bg.at_c(l) for l in range(4)]
    # sup |D^i e^{P(c)}|: e^{P_h(c)} e^{Ptil_0} (i = 0), e^{P_h(c)} (e^{Ptil_i} - 1) (i >= 1, B^i bound of e^phi - 1)
    eP = [ePh_c * iv.exp(Pt[0])] + [ePh_c * (iv.exp(Pt[i]) - 1) for i in range(1, 4)]
    # sup |D^l (e^P W)(c)| by Leibniz on sup bounds
    vcB = [sum((math.comb(l, i) * eP[i] * q[l - i]["wc"] for i in range(l + 1)), iv.mpf(0)) for l in range(4)]
    Ce = []
    for l in range(4):
        r3 = ePh_c * (iv.exp(Pt[l]) - 1)                               # e^P - e^{P_h(c)} (l = 0) / D^l e^P (l >= 1)
        r4 = [q[l]["yc"] / bg.c1, vcB[l] / bg.c1]
        r5 = [(q[l]["wc"] + q[l]["vc"]) / bg.c1, (q[l]["wc"] + q[l]["vc"]) / bg.c1,
              (q[l]["yc"] + q[l]["xc"]) / bg.c1, (q[l]["yc"] + q[l]["xc"]) / bg.c1]
        Ce.append(frob([r3] + r4 + r5))
    Cnorm = 1 + Ce[0]
    # initial row C_a
    Ya_der = []
    for l in range(4):
        tot = iv.mpf(0)
        for n in range(40):
            tot += e ** n * iv.mpf(n + 1) ** l / math.factorial(n)
        tot += iv.mpf([0, 1e-100])
        Ya_der.append(2 * E5 * e * tot)
    Wa_der = [2 * e for l in range(4)]
    Ca = [2 * iv.sqrt(Wa_der[l] ** 2 + Ya_der[l] ** 2) for l in range(4)]
    A = [None]
    parts = []
    for j in (1, 2, 3):
        t1 = Cnorm * sum((math.comb(j, l) * Phi[l] * intfac[j - l] for l in range(1, j + 1)), iv.mpf(0))
        t2 = sum((math.comb(j, l) * Ce[l] * E_c[j - l] for l in range(1, j + 1)), iv.mpf(0))
        t3 = sum((math.comb(j, l) * Ca[l] for l in range(1, j + 1)), iv.mpf(0))
        A.append(t1 + t2 + t3)
        parts.append(dict(j=j, slab=float(up(t1)), terminal=float(up(t2)), initial=float(up(t3)),
                          A_upper=float(up(t1 + t2 + t3)), A_over_eps_upper=float(up((t1 + t2 + t3) / e))))
    def induct(b0q, C1=None):
        b0 = ivq(b0q * eps_q ** 2)
        C = [1 / b0]
        for j in (1, 2, 3):
            inner = iv.sqrt(sum((math.comb(j, i) * A[i] ** 2 * C[i - 1] ** 2 for i in range(1, j + 1)), iv.mpf(0)))
            Cj = (1 + inner) / b0
            if j == 1 and C1 is not None:
                Cj = iv.mpf(min(Cj.b, C1.b))
            C.append(Cj)
        return C
    C = induct(B0[eps_q])
    # hybrid: RS's certified order-1 floor (same norm by domination) as C_1, then the induction with b_0
    C_h = induct(B0[eps_q], 1 / ivq(B1_RS[eps_q] * eps_q ** 2))
    # S's independent order-zero floor (no RS input)
    C_S = induct(B0_S[eps_q])
    variants = {name: dict(C_s_upper=[float(up(x)) for x in CC], b_s_lower=[float(down(1 / x)) for x in CC],
                           b3_over_eps2_lower=float(down(1 / (CC[3] * e ** 2))),
                           r3_lower=float(down((1 / CC[3]) / (2 * PHI3[eps_q]))),
                           K_upper=float(up(4 * CC[3] + iv.pi / iv.sqrt(3) + iv.sqrt(2))))
                for name, CC in (("RS_order0_only", C), ("RS_order1_then_order0", C_h), ("S_order0_only", C_S))}
    out.update(b0=str(B0[eps_q]) + " eps^2", m0=float(up(m0)), m_m=[float(up(x)) for x in mm],
               Phi=[None] + [float(up(x)) for x in Phi[1:]], C_norm=float(up(Cnorm)),
               DlC=[float(up(x)) for x in Ce], DlCa=[float(up(x)) for x in Ca], E_c=[float(up(x)) for x in E_c],
               A=parts, C_s_upper=[float(up(x)) for x in C], b_s_lower=[float(down(1 / x)) for x in C],
               b3_over_eps2_lower=float(down(1 / (C[3] * e ** 2))), variants=variants)
    return out


if __name__ == "__main__":
    t0 = time.time()
    rows = [run(Fraction(3, 10000)), run(Fraction(1, 10000))]
    print(json.dumps(dict(rows=rows, wall_seconds=time.time() - t0,
                          meta=dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps)), indent=1))
