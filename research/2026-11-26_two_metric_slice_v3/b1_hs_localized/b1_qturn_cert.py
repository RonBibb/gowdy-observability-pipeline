"""Route B1, secondary target: an interval-certified level-s lower bound and C_s at the v2 quarter turn (configuration A).

Background: route 1's (lam = 0, K = 1, d = pi/4, a = 2, P_h(a) = 1/5), eps in (0, eps_max] at the enclosure level,
configuration A (V(c), dlambda_th(c)), homogeneous reference (Bessel-0 for the dP component, flat for e^P dQ).

1. Circle operator. For the exact circle normal n0 = -(cos th, sin th), T0(gamma) = (q S_1(D)(gamma n0_1), q S_fl(D)(gamma n0_2))
   couples gamma_{k-1} and gamma_{k+1} only:
     ||T0 gamma||_{H^s}^2 = sum_l D_l |g_l|^2 + sum_k e_k Re(g_{k-1} conj g_{k+1}),
     D_l = [w_{l+1}(a_{l+1}^2 + b_{l+1}^2) + w_{l-1}(a_{l-1}^2 + b_{l-1}^2)]/4,  e_k = w_k(a_k^2 - b_k^2)/2,  w_k = <k>^{2s},
   b_k = q_k S_fl,k (exact), |a_k - b_k| <= delta_k (route 2: delta_0 = |d - sqrt(ac) log(c/a)|/d, delta_k = B mu d/(a c k)).
   With eps_k = |e_k|/(<k-1>^s <k+1>^s):  khat0_s^2 >= min_l [D_l/w_l - (eps_{l+1} + eps_{l-1})/2]   (exact for |l| < L0,
   an analytic tail bound for |l| >= L0).
2. Perturbation to the true operator (Lemma P, configuration A): dn = n_c - n0 = [n(V0) - n0] + [n(V0 + R) - n(V0)],
   both by the mean-value form on interval jets (ellipse deformation tau in [0,1]; remainder R from the B^j bootstrap);
   khat_s >= (khat0_s - a_s)/(1 + b_s), a_s = RHS_s + B dn_0, b_s = RHS_s beta_s(N) + B beta_s(dn), khat_0 = khat0_0 - a_0.
3. Chain (gamma form): g_m = G_m E_m/khat_m, C_s <= sqrt(c/a) G_s (g_s + Leib_s + E_s), G_s = B exp(B d K_s).
Every operation is outward-rounded mpmath.iv (40 digits).
usage: python -B b1_qturn_cert.py EPS_MAX > out/qturn_cert_e<..>.json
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
from h2c_lib import A_IV, ZERO, iv, ivq, up, down, trig_jet, remainder_jet, TJ  # noqa: E402
import explicit_constants as R1  # noqa: E402
from h2_homog import Mode  # noqa: E402
import b1_constants as BC  # noqa: E402

L0 = 64


def circle_khat(d, c, s):
    B = iv.exp(iv.mpf(1) / 2)
    mu = iv.mpf(1) / 4
    a = A_IV
    assert float(down(1 / d)) > 1 and float(up(1 / d)) < 2     # q_0 = q_1 = 1/d, q_k = |k| for |k| >= 2

    def qk(k):
        k = abs(k)
        return 1 / d if k <= 1 else iv.mpf(k)

    def b(k):
        k = abs(k)
        if k == 0:
            return qk(0) * d            # |q_0 S_fl,0| = (1/d) d
        return qk(k) * abs(iv.sin(k * d)) / k

    def dl(k):
        k = abs(k)
        if k == 0:
            return abs(d - iv.sqrt(a * c) * iv.log(c / a)) / d
        return B * mu * d / (a * c * k)

    w = lambda k: (1 + iv.mpf(k) ** 2) ** s
    br = lambda k: iv.sqrt(1 + iv.mpf(k) ** 2) ** s

    def aa_lo(k):
        x = b(k) - dl(k)
        return iv.mpf(max(0.0, float(down(x)))) ** 2

    def eps_k(k):
        ek = w(k) * (2 * b(k) + dl(k)) * dl(k) / 2
        return ek / (br(k - 1) * br(k + 1))

    best = mpmath.inf
    arg = None
    for l in range(0, L0):
        Dl = (w(l + 1) * (aa_lo(l + 1) + b(l + 1) ** 2) + w(l - 1) * (aa_lo(l - 1) + b(l - 1) ** 2)) / 4
        val = Dl / w(l) - (eps_k(l + 1) + eps_k(l - 1)) / 2
        vlo = float(down(val))
        if vlo < best:
            best, arg = vlo, l
    # tail |l| >= L0: D_l/w_l >= (1 - 1/l)^{2s} (1/2 - delta_{l-1}) (sin^2((l+1)d) + sin^2((l-1)d) = 1 - cos(2ld) cos(2d))
    l = iv.mpf(L0)
    cs = abs(iv.cos(2 * d))
    tail = (1 - 1 / l) ** (2 * s) * ((1 - cs) / 2 - dl(L0 - 1)) - (1 + 1 / (l - 1) ** 2) ** s * (2 + dl(L0 - 1)) * dl(L0 - 1) / 2
    tlo = float(down(tail))
    m = min(best, tlo)
    return dict(khat0=float(down(iv.sqrt(iv.mpf(max(m, 0.0))))), min_value=m, argmin_l=arg, tail_lower=tlo,
                tail_above=bool(tlo > best))


def dn_circle_jets(bg, rho_val, nbox=2048, n=3):
    """sup |d^j (n_c - n0)| over theta and eps in (0, eps]: ellipse part plus remainder part (mean-value forms)."""
    e = bg.eps
    rder = {j: bg.rho[j] / (2 * bg.c1 * e) for j in range(1, n + 2)}
    D = bg.D
    A1, _ = bg.m1.at(D)
    C = A_IV + D
    PHc = ivq(Fraction(1, 5)) - iv.log(C / 2) / 2
    Bp = iv.exp(PHc) * iv.cos(D)
    supE = [ZERO] * (n + 1)
    supR = [ZERO] * (n + 1)
    TWO_PI = 2 * iv.pi
    tau = iv.mpf([0, 1])
    for k in range(nbox):
        X = iv.mpf([(TWO_PI * k / nbox).a, (TWO_PI * (k + 1) / nbox).b])
        sn, cn = trig_jet("sin", 1, X, n), trig_jet("cos", 1, X, n)
        # ellipse deformation V_tau = (-(B' + tau (A1 - B')) sin, B' cos), w = (-(A1 - B') sin, 0)
        V1 = sn * (-(Bp + tau * (A1 - Bp)))
        V2 = cn * Bp
        W1, W2 = sn * (-(A1 - Bp)), cn * ZERO
        for (P1, P2, Q1, Q2, sup) in ((V1, V2, W1, W2, supE),):
            g = P1 * P1 + P2 * P2
            gm = g.pow(iv.mpf(-1) / 2)
            nu1, nu2 = P1 * gm, P2 * gm
            n1, n2 = -nu2, nu1
            f = (n1 * Q1 + n2 * Q2) * gm
            d1, d2 = -(f * nu1), -(f * nu2)
            for j in range(n + 1):
                v = iv.sqrt(d1.der(j) ** 2 + d2.der(j) ** 2)
                sup[j] = iv.mpf(max(sup[j].b, v.b))
        # remainder part around V0 = (-A1 sin, B' cos)
        V1 = sn * (-A1)
        V2 = cn * Bp
        R1j = remainder_jet(rho_val, rder, n)
        R2j = remainder_jet(rho_val, rder, n)
        P1, P2 = V1 + R1j, V2 + R2j
        g = P1 * P1 + P2 * P2
        gm = g.pow(iv.mpf(-1) / 2)
        nu1, nu2 = P1 * gm, P2 * gm
        n1, n2 = -nu2, nu1
        f = (n1 * R1j + n2 * R2j) * gm
        d1, d2 = -(f * nu1), -(f * nu2)
        for j in range(n + 1):
            v = iv.sqrt(d1.der(j) ** 2 + d2.der(j) ** 2)
            supR[j] = iv.mpf(max(supR[j].b, v.b))
    return [supE[j] + supR[j] for j in range(n + 1)], supE, supR


def beta(phi, kh, s):
    tot = ZERO
    for i in range(s + 1):
        inner = sum((math.comb(i, j) * phi[j] / kh[i - j] for j in range(1, i + 1)), ZERO)
        tot += math.comb(s, i) * inner ** 2
    return iv.sqrt(tot)


def main(eps_q):
    t0 = time.time()
    r1 = R1.Background(1, 2, Fraction(1, 5), Fraction(eps_q), "quarter")
    lin = r1.linear_constants(3)
    D = r1.d
    bg = LB.Bg(eps_q, 0, D, D, smax=3, mode_cls=Mode)
    e = bg.eps
    c1, c2 = bg.c1, bg.c2
    Bh = iv.exp(iv.mpf(1) / 2)
    rho_val = bg.rho[0] / (2 * bg.c1 * bg.eps)
    # 1. circle operator
    circ = [circle_khat(D, A_IV + D, s) for s in range(4)]
    # 2. perturbation constants
    dn, dnE, dnR = dn_circle_jets(bg, rho_val)
    tb = LB.terminal_bounds(bg, rho_val, nsub=1, nbox=1024)
    N = [iv.mpf(1)] + list(tb["nu"])
    G, RHS, Kw = [], [], []
    for s in range(4):
        Ks, _, _ = BC.wiener_K(bg, s)
        Gs = Bh * iv.exp(Bh * D * Ks)
        G.append(Gs)
        RHS.append(Gs - Bh)
        Kw.append(Ks)
    kh = []
    det = []
    for s in range(4):
        k0 = iv.mpf(circ[s]["khat0"]) * (1 - iv.mpf(10) ** -12)
        a_s = RHS[s] + Bh * dn[0]
        if s == 0:
            b_s = ZERO
        else:
            b_s = RHS[s] * beta(N, kh, s) + Bh * beta(dn, kh, s)
        kt = (k0 - a_s) / (1 + b_s)
        kh.append(iv.mpf(down(kt)))
        det.append(dict(s=s, khat_circle_lower=float(down(k0)), circle_argmin_l=circ[s]["argmin_l"],
                        circle_tail_lower=circ[s]["tail_lower"], a_s_upper=float(up(a_s)), b_s_upper=float(up(b_s)),
                        khat_true_lower=float(down(kt)), G_s_upper=float(up(G[s])), RHS_s_upper=float(up(RHS[s]))))
    # 3. chain
    ph, phl2 = BC.phi_jets(bg, rho_val, nsub=1, nbox=1024)
    Phi = [x / e for x in ph]
    PhiL2 = [x / e for x in phl2]
    U, Omt, Omth = [], [], []
    for j in range(4):
        qq = bg.at_c(j)
        U.append(qq["U"])
        Omt.append(qq["Om_t"])
        Omth.append(qq["Om_th"])
    WU = [sum((math.comb(r, q) * Omth[q] * U[r - q] for q in range(r + 1)), ZERO) for r in range(4)]
    qmax = iv.mpf(max(1.0, float(up(1 / D))))
    sc = iv.sqrt(c2 / A_IV)
    E = []
    for s in range(4):
        MPhi = BC.leibniz_mult_sob(Phi, PhiL2, s)
        E.append([qmax + MPhi * (BC.leibniz_mult(U, s) + BC.leibniz_mult(WU, s)) + 1 / (2 * c1) + BC.leibniz_mult(Omt, s),
                  MPhi / (2 * c1)])
    g, C = [], []
    for s in range(4):
        if kh[s].a <= 0:
            C.append(None)
            g.append(None)
            continue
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
    radii = {}
    for s_ in (1, 3):
        if C[s_]:
            best = R1.radius_search(r1, s_, C[s_])
            radii[f"r{s_}_lower"] = float(best[0]) if best else None
            radii[f"L{s_}_upper"] = best[1]["variation_over_r_upper"] if best else None
    return dict(eps_max=str(eps_q), d="pi/4", lam=0, config="A", reference="homogeneous (Bessel-0 / flat)", radii=radii,
                circle=circ, dn_sup_upper=[float(up(x)) for x in dn], dn_ellipse_upper=[float(up(x)) for x in dnE],
                dn_remainder_upper=[float(up(x)) for x in dnR], N_nu_c_upper=[float(up(x)) for x in tb["nu"]],
                levels=det, E_s_upper=[[float(up(x)) for x in Es] for Es in E], C_s_upper=C,
                C3_over_C0=(C[3] / C[0]) if C[3] else None, route1_C=route1, route1_C3_over_C0=route1[3] / route1[0],
                label="interval-certified (every step outward-rounded; circle operator exact in Fourier; Lemma P)",
                wall_seconds=time.time() - t0)


if __name__ == "__main__":
    print(json.dumps(main(Fraction(sys.argv[1])), indent=1))
