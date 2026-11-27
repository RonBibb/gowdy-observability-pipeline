"""Route B1: certified pieces of the T-level H^s chain on the half-turn cell (configuration D, two harmonics).

The chain (DERIVATION_B1.md section 3): for the readings R_s = ||V(c)||_{H^{s+1}} + ||dlambda_th(c)||_{H^s} +
||dlambda_th(a)||_{H^s} and the T-level H^s lower bound (LB_s)  ||T gamma||_{H^s} >= khat_s ||gamma n_c||_{H^s},

    ||f||_{H^s} <= sqrt(c/a) G_s [ (1/khat_s)(max(1, M_s(nu_a)) G_s E_s + sqrt(a/c) F_s) + E_s ]   (per reading type),

with E_s the H^s terminal energy of the remainder data and F_s the bound of ||f_nu||_{H^s}, both linear in the readings:
    E_s = [1 + M_s(Phi)(M_s(U_t) + M_s(U_t om_th)) + 1/(2c) + M_s(om_t),  M_s(Phi)/(2c),  0],
    F_s = [0, 0, M_s(1/|U_th(a)|)/(2a)],
Phi = U_th(c)/|U_th(c)|^2 (so that beta_nu nu_c = Phi l, l = -dlambda_th(c)/(2c) - <U_t(c), D_th V(c)>).
M_s(phi) is the Leibniz-matrix bound of the H^s multiplier norm from sup bounds phi_j >= sup|d^j phi|:
    M_s = || D^{1/2} L D^{-1/2} ||_2,  L_{i,m} = C(i, i-m) phi_{i-m},  D = diag C(s, i),
because ||u||_{H^s}^2 = sum_i C(s,i) ||d^i u||^2. G_s = B exp(B d2 K_s) is the H^s transfer bound of the true
propagator, K_s = 2 sqrt2 m_om + d2 m_Mr with B^s (Wiener) norms of omega and M0 - M_h (route 1's level(m) with both
harmonics); G_0 is H2's certified G. Every bound is outward-rounded mpmath.iv (40 digits) on exact rational inputs,
for every eps in (0, eps_max] at the background-enclosure level and every d in the cell.

Interval jets of Phi = V/|V|^2, V = U_th(c)/eps = V0 + dV, on H2C's theta-boxes and delay sub-cells (H2C terminal_bounds).

usage (pinned shell, from b1_hs_localized):
    python -B b1_constants.py EPS_MAX CONTROL_JSON > out/constants_e<..>.json
CONTROL_JSON is this route's rerun of H2C's halfturn certificate (out/control_h2c_halfturn_e*.json), which supplies H2's
certified kappa, G, rho_max, min|U_th(c)|/eps and min|U_th(a)|/eps.
"""
import json
import math
import os
import platform
import sys
import time
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)
sys.path.insert(0, os.path.join(H2C, "inputs"))

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import A_IV, EP0, E5, ZERO, iv, ivq, up, down, w, TJ, trig_jet, remainder_jet, sym  # noqa: E402
from h2_homog import Mode  # noqa: E402

D1C, D2C = Fraction(7849, 5000), Fraction(7859, 5000)
LAM = Fraction(3, 100)
SMAX = 3


def fl(x):
    return float(up(x)) if isinstance(x, mpmath.ctx_iv.ivmpf) else float(x)


def leibniz_mult(phis, s):
    """Upper bound of the H^s multiplier norm from sup bounds phis[j] >= sup|d^j phi| (j = 0..s)."""
    X = [[ZERO] * (s + 1) for _ in range(s + 1)]
    for i in range(s + 1):
        for m in range(i + 1):
            X[i][m] = iv.sqrt(iv.mpf(math.comb(s, i))) * math.comb(i, i - m) * iv.mpf(phis[i - m]) / iv.sqrt(iv.mpf(math.comb(s, m)))
    fro = iv.sqrt(sum((X[i][m] ** 2 for i in range(s + 1) for m in range(s + 1)), ZERO))
    n1 = max(sum((abs(X[i][m]) for i in range(s + 1)), ZERO).b for m in range(s + 1))
    ninf = max(sum((abs(X[i][m]) for m in range(s + 1)), ZERO).b for i in range(s + 1))
    return iv.mpf(min(fro.b, iv.sqrt(iv.mpf(n1) * iv.mpf(ninf)).b))


def phi_jets(bg, rho_val, nsub=8, nbox=1024, n=3):
    """sup over th, d in the cell and eps in (0, eps] of |d^j Phi~|, Phi~ = V/|V|^2 (= eps Phi), j = 0..n (Euclidean),
    plus mu~^(j) = |d^j (1/|V|)| and |d^j nu_c| for reference (H2C terminal_bounds on the same boxes)."""
    e, L = bg.eps, bg.lam
    rder = {j: bg.rho[j] / (2 * bg.c1 * e) for j in range(1, n + 2)}
    ph = [ZERO] * (n + 1)
    l2 = [ZERO] * (n + 1)
    mu0 = ZERO
    TWO_PI = 2 * iv.pi
    D_all = bg.D
    for s_i in range(nsub):
        acc = [ZERO] * (n + 1)
        lo = D_all.a + (D_all.b - D_all.a) * s_i / nsub
        hi = D_all.a + (D_all.b - D_all.a) * (s_i + 1) / nsub
        D = iv.mpf([lo, hi])
        A1, _ = bg.m1.at(D)
        A2, _ = bg.m2.at(D)
        C = A_IV + D
        PHc = ivq(Fraction(1, 5)) - iv.log(C / 2) / 2
        Bc = iv.exp(PHc) * iv.cos(D)
        B2 = iv.exp(PHc) * iv.cos(2 * D)
        for k in range(nbox):
            X = iv.mpf([(TWO_PI * k / nbox).a, (TWO_PI * (k + 1) / nbox).b])
            V1 = trig_jet("sin", 1, X, n) * (-A1) + trig_jet("sin", 2, X, n) * (-2 * L * A2)
            V2 = trig_jet("cos", 1, X, n) * Bc + trig_jet("cos", 2, X, n) * (2 * L * B2)
            R = remainder_jet(rho_val, rder, n)
            V1 = V1 + R
            V2 = V2 + R
            g = V1 * V1 + V2 * V2
            assert g.c[0].a > 0
            gi = g.pow(iv.mpf(-1))
            P1, P2 = V1 * gi, V2 * gi
            mu0 = iv.mpf(max(mu0.b, (1 / iv.sqrt(g.c[0])).b))
            for j in range(n + 1):
                v = iv.sqrt(P1.der(j) ** 2 + P2.der(j) ** 2)
                if j == 0:
                    v = iv.mpf(min(v.b, (1 / iv.sqrt(g.c[0])).b))
                ph[j] = iv.mpf(max(ph[j].b, v.b))
                acc[j] += iv.mpf(v.b) ** 2 / nbox
        for j in range(n + 1):
            l2[j] = iv.mpf(max(l2[j].b, iv.sqrt(acc[j]).b))
    return ph, l2


def phi_a_jets(eps_q, lam_q, nbox=2048, n=3):
    """sup and normalized L^2 bounds of |d^j Phi~_a|, Phi~_a = W/|W|^2, W = U_th(a)/eps exact (eps in [0, eps_q])."""
    Lq = ivq(lam_q)
    E = iv.mpf([0, ivq(eps_q).b])
    ph = [ZERO] * (n + 1)
    acc = [ZERO] * (n + 1)
    TWO_PI = 2 * iv.pi
    for k in range(nbox):
        X = iv.mpf([(TWO_PI * k / nbox).a, (TWO_PI * (k + 1) / nbox).b])
        s1, s2 = trig_jet("sin", 1, X, n), trig_jet("sin", 2, X, n)
        c1, c2 = trig_jet("cos", 1, X, n), trig_jet("cos", 2, X, n)
        h = c1 + c2 * Lq
        g1 = c1 + c2 * (2 * Lq)
        W1 = -(s1 + s2 * (2 * Lq))
        W2 = ((h * E).exp() * g1) * E5
        g = W1 * W1 + W2 * W2
        assert g.c[0].a > 0
        gi = g.pow(iv.mpf(-1))
        P1, P2 = W1 * gi, W2 * gi
        for j in range(n + 1):
            v = iv.sqrt(P1.der(j) ** 2 + P2.der(j) ** 2)
            if j == 0:
                v = iv.mpf(min(v.b, (1 / iv.sqrt(g.c[0])).b))
            ph[j] = iv.mpf(max(ph[j].b, v.b))
            acc[j] += iv.mpf(v.b) ** 2 / nbox
    return ph, [iv.sqrt(x) for x in acc]


C_SOB1 = None


def c_sob1():
    """(sum_k <k>^{-2})^{1/2} = (pi coth pi)^{1/2}: ||v||_inf <= c ||v||_{H^1}."""
    e2 = iv.exp(2 * iv.pi)
    return iv.sqrt(iv.pi * (e2 + 1) / (e2 - 1))


def leibniz_mult_sob(phis, l2s, s):
    """Refined multiplier bound: for each Leibniz term with j >= 1 derivatives on phi and m = i - j <= s - 1 on u, use
    min over the two estimates sup|d^j phi| ||d^m u|| and ||d^j phi||_{L^2} c_sob (||d^m u|| + ||d^{m+1} u||)
    (pattern chosen per term to minimize the final operator norm: any fixed pattern is a valid bound)."""
    import itertools
    cs = c_sob1()
    terms = [(i, j) for i in range(s + 1) for j in range(1, i + 1) if i - j + 1 <= s]
    best = leibniz_mult(phis, s)
    if s == 0:
        return best
    for pat in itertools.product((0, 1), repeat=len(terms)):
        X = [[ZERO] * (s + 1) for _ in range(s + 1)]
        use = dict(zip(terms, pat))
        for i in range(s + 1):
            for j in range(i + 1):
                m = i - j
                coef = math.comb(i, j)
                if use.get((i, j), 0):
                    X[i][m] += coef * iv.mpf(l2s[j]) * cs
                    X[i][m + 1] += coef * iv.mpf(l2s[j]) * cs
                else:
                    X[i][m] += coef * iv.mpf(phis[j])
        for i in range(s + 1):
            for m in range(s + 1):
                X[i][m] = X[i][m] * iv.sqrt(iv.mpf(math.comb(s, i))) / iv.sqrt(iv.mpf(math.comb(s, m)))
        fro = iv.sqrt(sum((X[i][m] ** 2 for i in range(s + 1) for m in range(s + 1)), ZERO))
        n1 = max(sum((abs(X[i][m]) for i in range(s + 1)), ZERO).b for m in range(s + 1))
        ninf = max(sum((abs(X[i][m]) for m in range(s + 1)), ZERO).b for i in range(s + 1))
        val = iv.mpf(min(fro.b, iv.sqrt(iv.mpf(n1) * iv.mpf(ninf)).b))
        if val.b < best.b:
            best = val
    return best


def wiener_K(bg, m):
    """K_m = 2 sqrt2 m_om + d2 m_Mr in B^m (Wiener) norms on [a, c2] for both harmonics (route 1 level(m))."""
    e, L, c2 = bg.eps, bg.lam, bg.c2
    S = LB.lin_sum(m, L)
    rho = bg.rho[m]
    m_om = e * E5 * S + rho / (2 * A_IV)
    vbar = e * c2 * S + rho / 2
    xbar = e * EP0 * iv.sqrt(c2) * S + rho / 2
    E11 = 4 * xbar ** 2
    E12 = 4 * vbar * xbar
    E21 = xbar
    E22 = vbar + 2 * vbar ** 2 + 2 * xbar ** 2
    m_Mr = iv.sqrt(E11 ** 2 + E12 ** 2 + E21 ** 2 + E22 ** 2) / A_IV ** 2
    return iv.mpf((2 * iv.sqrt(2) * m_om + ivq(D2C) * m_Mr).b), iv.mpf(m_om.b), iv.mpf(m_Mr.b)


def main(eps_q, ctrl):
    t0 = time.time()
    J = json.load(open(ctrl))
    assert J["eps_max"] == str(eps_q) and J["lam"] == str(LAM)
    h2 = J["h2_cell"]
    kap0 = iv.mpf(math.nextafter(J["kappa_lower"], -math.inf))
    G0 = iv.mpf(math.nextafter(J["G0_upper"], math.inf))
    rho_val = iv.mpf(math.nextafter(h2["rho_max"], math.inf))
    mU_h2 = iv.mpf(math.nextafter(h2["min_U_over_eps_lower"], -math.inf))
    mUa_h2 = iv.mpf(math.nextafter(h2["min_Ua_over_eps_lower"], -math.inf))
    bg = LB.Bg(eps_q, LAM, D1C, D2C, smax=SMAX, mode_cls=Mode)
    e = bg.eps
    # sup bounds at c (H2C background_table): U_t, omega_t, omega_th, j = 0..3
    U, Omt, Omth = [], [], []
    for j in range(SMAX + 1):
        q = bg.at_c(j)
        U.append(q["U"])
        Omt.append(q["Om_t"])
        Omth.append(q["Om_th"])
    WU = [sum((math.comb(r, q) * Omth[q] * U[r - q] for q in range(r + 1)), ZERO) for r in range(SMAX + 1)]
    # terminal Phi jets
    ph, phl2 = phi_jets(bg, rho_val)
    ph0_h2 = 1 / mU_h2                       # sup |Phi~| = 1/min|V| from H2's certified min
    ph = [iv.mpf(min(ph[0].b, ph0_h2.b))] + ph[1:]
    phl2 = [iv.mpf(min(phl2[0].b, ph[0].b))] + phl2[1:]
    Phi = [x / e for x in ph]
    PhiL2 = [x / e for x in phl2]
    pha, phal2 = phi_a_jets(eps_q, LAM)
    pha = [iv.mpf(min(pha[0].b, (1 / mUa_h2).b))] + pha[1:]
    Phia = [x / e for x in pha]
    PhiaL2 = [x / e for x in phal2]
    # initial bounds (H2C initial_bounds): 1/|U_th(a)| and nu_a
    ib = LB.initial_bounds(eps_q, LAM, nbox=2048)
    mua = list(ib["mu_tilde"])
    mua[0] = iv.mpf(min(mua[0].b, (1 / mUa_h2).b))
    mua = [x / e for x in mua]
    Na = [iv.mpf(1)] + list(ib["nu"])
    B = iv.exp(iv.mpf(1) / 2)
    c1, c2 = bg.c1, bg.c2
    sc = iv.sqrt(c2 / A_IV)
    sa = iv.sqrt(A_IV / c1)
    rows = []
    for s in range(SMAX + 1):
        if s == 0:
            Gs, Ks = G0, None
        else:
            Ks, m_om, m_Mr = wiener_K(bg, s)
            Gs = B * iv.exp(B * ivq(D2C) * Ks)
        MPhi0 = leibniz_mult(Phi, s)
        MPhi = leibniz_mult_sob(Phi, PhiL2, s)
        MPhia = leibniz_mult_sob(Phia, PhiaL2, s)
        MUt = leibniz_mult(U, s)
        MUw = leibniz_mult(WU, s)
        Momt = leibniz_mult(Omt, s)
        Mmua = leibniz_mult(mua, s)
        MNa = leibniz_mult(Na, s)
        Es = [1 + MPhi * (MUt + MUw) + 1 / (2 * c1) + Momt, MPhi / (2 * c1), ZERO]
        Fs = [ZERO, ZERO, Mmua / (2 * A_IV)]
        Mx = iv.mpf(max(1.0, float(up(MNa))))
        # C_s(khat) per reading type t:  sc Gs [ (Mx Gs Es_t + sa Fs_t)/khat + Es_t ]  =  alpha_t / khat + beta_t
        alpha = [sc * Gs * (Mx * Gs * Es[t] + sa * Fs[t]) for t in range(3)]
        beta = [sc * Gs * Es[t] for t in range(3)]
        # quotient output norm (DERIVATION_B1.md section 3.3): no M_s(nu_a) on the remainder, f_nu nu_a = Phi_a dl_th(a)/(2a)
        Fq = [ZERO, ZERO, MPhia / (2 * A_IV)]
        alpha_q = [sc * Gs * (Gs * Es[t] + sa * Fq[t]) for t in range(3)]
        rows.append(dict(s=s, G_s_upper=fl(Gs), K_s_upper=fl(Ks) if Ks is not None else None,
                         M_Phi_upper=fl(MPhi), M_Ut_upper=fl(MUt), M_Ut_omth_upper=fl(MUw), M_omt_upper=fl(Momt),
                         M_inv_Ua_upper=fl(Mmua), M_nu_a_upper=fl(MNa), E_s_coef_upper=[fl(x) for x in Es],
                         F_s_coef_upper=[fl(x) for x in Fs], alpha_upper=[fl(x) for x in alpha],
                         beta_upper=[fl(x) for x in beta], M_Phi_plain_leibniz_upper=fl(MPhi0), M_Phi_a_upper=fl(MPhia),
                         alpha_quotient_upper=[fl(x) for x in alpha_q]))
    out = dict(eps_max=str(eps_q), lam=str(LAM), cell=[str(D1C), str(D2C)], control_json=os.path.abspath(ctrl),
               kappa0_lower=float(down(kap0)), G0_upper=fl(G0), rho_max=fl(rho_val),
               sup_Phi_tilde_upper=[fl(x) for x in ph], L2_Phi_tilde_upper=[fl(x) for x in phl2],
               sup_Phi_a_tilde_upper=[fl(x) for x in pha], L2_Phi_a_tilde_upper=[fl(x) for x in phal2], sup_Ut_c=[fl(x) for x in U], sup_omt_c=[fl(x) for x in Omt],
               sup_omth_c=[fl(x) for x in Omth], sup_inv_Ua_tilde=[fl(x * e) for x in mua], sup_nu_a=[fl(x) for x in Na],
               rows=rows, wall_seconds=time.time() - t0,
               formula="C_s <= max_t (alpha_t/khat_s + beta_t) with the plain output norm (LB_s), and "
                       "C_s <= max_t (alpha_quotient_t/khat_s + beta_t) with the quotient output norm (LB'_s); "
                       "at s = 0 both norms coincide and khat_0 = kappa0 (H2 cell)",
               meta=dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, argv=sys.argv[1:]))
    c0 = [r / float(down(kap0)) + b for r, b in zip(rows[0]["alpha_upper"], rows[0]["beta_upper"])]
    out["C0_check_upper"] = max(c0)
    return out


if __name__ == "__main__":
    res = main(Fraction(sys.argv[1]), sys.argv[2])
    print(json.dumps(res, indent=1))
