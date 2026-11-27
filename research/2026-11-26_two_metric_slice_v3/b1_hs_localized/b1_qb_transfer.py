"""Route QB (wave C), step (i): the transfer test from the explicit leading operator to the true operator at the frozen
point lam = 3/100, eps = 1e-4, d = pi/2 (configuration D), for the low-band block of Lemma S (DERIVATION_B1.md s. 5).

Lemma S for the TRUE operator needs sigma_D, ell of L_true = (T_true (x) I)^+ E_true P. The only explicit operator is the
leading one T0 (leading tangent n0, homogeneous propagator); per low-band mode l (|l| <= 256), with x_l = B e_l
(||x_l|| = <l>^s), a certified bound on the change of the corresponding column:
   ||(L_true - L0) e_l|| / <l>^s <= beta_l = ||dE e_l||/(kappa <l>^s) + (3 delta_T/kappa^2) ||E0 e_l||/<l>^s,
dE = E_true - E0 (stacked commutators), delta_T = ||T_true - T0||_{L^2} <= RHS_0 + B sup|dn|, E0 e_l bounded by the
Leibniz sups of n0 (<= N^(j)) and nu_a. ||dE e_l|| collects (C(s,i)^{1/2} times, root-sum-square over i):
   tangent part     B sum_{m>=1} C(i,m)|l|^{i-m} dn_m + B sum_{j>=1} C(i,j) N_a^(j) sum_r C(i-j,r)|l|^{i-j-r} dn_r,
   propagator part  RHS_0 sum_{j>=1} C(i,j)|l|^{i-j} N^(j) + G^2 d2 sum_{j>=1} C(i,j) K^(j) nu_{i-j}(l)
                    + RHS_3 sum_{j>=1} C(i,j) N_a^(j) nu_{i-j}(l),   nu_p(l) = sum_r C(p,r)|l|^{p-r} N^(r).
The perturbation of sigma_D is at most (sum_l beta_l^2)^{1/2} (Frobenius over the low band); the transfer can certify a
target sigma_D >= tau only if that sum is below sigma_D(leading) - tau. Every bound is outward-rounded mpmath.iv.
Certified dn jets at the single delay d = pi/2 (H2C boxes, nsub = 1).

usage: python -B b1_qb_transfer.py CONTROL_JSON > out/qb_transfer_pi2_e1e-4.json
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
from h2c_lib import A_IV, ZERO, iv, ivq, up, down, trig_jet, remainder_jet  # noqa: E402
from h2_homog import Mode  # noqa: E402
import b1_constants as BC  # noqa: E402

LAM = Fraction(3, 100)
EPS = Fraction(1, 10000)
SIG_LEAD = {1: 0.4824871444123749, 2: 0.5562990135420207, 3: 0.20790596407006126}   # float, accurate tangent, pi/2
ELL_LEAD = {1: 0.004654426282164597, 2: 0.009316929927816062, 3: 0.013988726973623276}
TARGET_SIG, TARGET_ELL = 0.20, 0.015


def dn_jets_point(bg, rho_val, nbox=1024, n=3):
    e, L = bg.eps, bg.lam
    rder = {j: bg.rho[j] / (2 * bg.c1 * e) for j in range(1, n + 2)}
    D = bg.D
    A1, _ = bg.m1.at(D)
    A2, _ = bg.m2.at(D)
    C = A_IV + D
    PHc = ivq(Fraction(1, 5)) - iv.log(C / 2) / 2
    Bc = iv.exp(PHc) * iv.cos(D)
    B2 = iv.exp(PHc) * iv.cos(2 * D)
    sup = [ZERO] * (n + 1)
    TWO_PI = 2 * iv.pi
    for k in range(nbox):
        X = iv.mpf([(TWO_PI * k / nbox).a, (TWO_PI * (k + 1) / nbox).b])
        V1 = trig_jet("sin", 1, X, n) * (-A1) + trig_jet("sin", 2, X, n) * (-2 * L * A2)
        V2 = trig_jet("cos", 1, X, n) * Bc + trig_jet("cos", 2, X, n) * (2 * L * B2)
        R1 = remainder_jet(rho_val, rder, n)
        R2 = remainder_jet(rho_val, rder, n)
        W1, W2 = V1 + R1, V2 + R2
        g = W1 * W1 + W2 * W2
        gm = g.pow(iv.mpf(-1) / 2)
        nu1, nu2 = W1 * gm, W2 * gm
        n1, n2 = -nu2, nu1
        f = (n1 * R1 + n2 * R2) * gm
        d1, d2 = -(f * nu1), -(f * nu2)
        for j in range(n + 1):
            v = iv.sqrt(d1.der(j) ** 2 + d2.der(j) ** 2)
            sup[j] = iv.mpf(max(sup[j].b, v.b))
    return sup


def main(ctrl):
    t0 = time.time()
    J = json.load(open(ctrl))
    kap = iv.mpf(math.nextafter(J["kappa_lower"], -math.inf))
    G = iv.mpf(math.nextafter(J["G0_upper"], math.inf))
    rho_val = iv.mpf(math.nextafter(J["h2_cell"]["rho_max"], math.inf))
    D = iv.pi / 2
    bg = LB.Bg(EPS, LAM, D, D, smax=3, mode_cls=Mode)
    dn = dn_jets_point(bg, rho_val)
    tb = LB.terminal_bounds(bg, rho_val, nsub=1, nbox=1024)
    N = [iv.mpf(1)] + list(tb["nu"])
    Na = [iv.mpf(1)] + [iv.mpf(math.nextafter(x, math.inf)) for x in J["initial"]["N_nu_a_upper"]]
    Kj = [ZERO] + [iv.mpf(math.nextafter(x, math.inf)) for x in J["K"][1:]]
    Bh = iv.exp(iv.mpf(1) / 2)
    RHS0 = G - Bh
    K3, _, _ = BC.wiener_K(bg, 3)
    RHS3 = Bh * (iv.exp(Bh * D * K3) - 1)
    d2 = D
    deltaT = RHS0 + Bh * dn[0]
    out_levels = []
    for s in (1, 2, 3):
        betas, fails_tight, fails_loose = [], [], []
        tot2 = ZERO
        for l in range(0, 257):
            L_ = iv.mpf(l)

            def nu_p(p):
                return sum((math.comb(p, r) * L_ ** (p - r) * N[r] for r in range(p + 1)), ZERO)

            def dnu_p(p):
                return sum((math.comb(p, r) * L_ ** (p - r) * dn[r] for r in range(p + 1)), ZERO)

            dE2, E02 = ZERO, ZERO
            for i in range(s + 1):
                tang = Bh * sum((math.comb(i, m) * L_ ** (i - m) * dn[m] for m in range(1, i + 1)), ZERO) + \
                    Bh * sum((math.comb(i, j) * Na[j] * dnu_p(i - j) for j in range(1, i + 1)), ZERO)
                prop = RHS0 * sum((math.comb(i, j) * L_ ** (i - j) * N[j] for j in range(1, i + 1)), ZERO) + \
                    G * G * d2 * sum((math.comb(i, j) * Kj[j] * nu_p(i - j) for j in range(1, i + 1)), ZERO) + \
                    RHS3 * sum((math.comb(i, j) * Na[j] * nu_p(i - j) for j in range(1, i + 1)), ZERO)
                e0 = Bh * sum((math.comb(i, j) * L_ ** (i - j) * N[j] for j in range(1, i + 1)), ZERO) + \
                    Bh * sum((math.comb(i, j) * Na[j] * nu_p(i - j) for j in range(1, i + 1)), ZERO)
                dE2 += math.comb(s, i) * (tang + prop) ** 2
                E02 += math.comb(s, i) * e0 ** 2
            w = (1 + L_ ** 2) ** (iv.mpf(s) / 2)
            beta = iv.sqrt(dE2) / (kap * w) + 3 * deltaT / kap ** 2 * iv.sqrt(E02) / w
            b = float(up(beta))
            betas.append(b)
            tot2 += iv.mpf(b) ** 2 * (1 if l == 0 else 2)       # modes +l and -l
            if b > SIG_LEAD[s] - TARGET_SIG:
                fails_tight.append(l)
            if b > 0.1:
                fails_loose.append(l)
        frob = float(up(iv.sqrt(tot2)))
        out_levels.append(dict(
            s=s, sigma_D_leading_float=SIG_LEAD[s], ell_leading_float=ELL_LEAD[s],
            margin_sigma_for_target=SIG_LEAD[s] - TARGET_SIG, margin_ell_for_target=TARGET_ELL - ELL_LEAD[s],
            beta_l_upper={str(l): betas[l] for l in (0, 1, 2, 3, 5, 8, 10, 16, 20, 32, 64, 128, 256)},
            frobenius_bound_upper=frob, failing_modes_vs_target_margin=[min(fails_tight), max(fails_tight)] if fails_tight else [],
            n_failing_vs_target_margin=len(fails_tight), failing_modes_beta_gt_0p1=[min(fails_loose), max(fails_loose)] if fails_loose else [],
            transfer_certifies_target=bool(frob < SIG_LEAD[s] - TARGET_SIG)))
    return dict(point=dict(lam="3/100", eps="1/10000", d="pi/2", configuration="D"),
                kappa_true_lower=float(down(kap)), G0_upper=float(up(G)), RHS0_upper=float(up(RHS0)),
                RHS3_upper=float(up(RHS3)), delta_T_upper=float(up(deltaT)),
                sup_dn_point_upper=[float(up(x)) for x in dn], N_nu_c_point_upper=[float(up(x)) for x in tb["nu"]],
                levels=out_levels, wall_seconds=time.time() - t0,
                label="interval-certified bounds (beta_l); sigma_D, ell of the leading operator are float inputs")


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
