#!/usr/bin/env python3
"""Route TC: explicit constants of prop:low-velocity-difference (low_velocity_tail.tex) at s = 3, v* = 1/2,
tau0 = -log 2 (a = 2), for pairs of solutions with a common initial orbit position, as in H2C's composed statement.

Derivation: TC_REVIEW.md section 3, steps T0-T8. Every "C" of the proof is replaced by a closed form in
s, v*, a, delta and the initial orbit-field norms. No constant depends on the margin delta - ||Z(tau0)||.

Upper bounds: mpmath.iv, outward rounding, 40 digits, exact rational inputs.
Lower-bound control: the exact eps = 0 linearization of the tail map (closed forms in J0, Y0, sin, cos),
evaluated with mpmath at 40 digits (not interval arithmetic; the comparison margins are large).

Usage: python -B tc_constants.py out/tc_constants.json
"""
import json
import math
import platform
import sys
from fractions import Fraction as Fr

import mpmath
from mpmath import iv, mp

iv.dps = 40
mp.dps = 40


def q(x):
    x = Fr(x)
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)


def up(x):
    v = float(x.b)
    return v if mpmath.mpf(v) >= x.b else math.nextafter(v, math.inf)


def down(x):
    v = float(x.a)
    return v if mpmath.mpf(v) <= x.a else math.nextafter(v, -math.inf)


S = 3
VSTAR = Fr(1, 2)
CC = min(VSTAR, 1 - VSTAR)     # damping c = min(v*, 1 - v*)
A_RAT = 2                      # a = e^{-tau0}, tau0 = -log 2
LAM = Fr(3, 100)               # eta / eps


def tail_constants(eps0, lam=LAM):
    """Constants T1-T8 for every eps in (0, eps0] (orbit bounds are monotone in eps); eta = lam eps."""
    a = q(A_RAT)
    c = q(CC)
    vs = q(VSTAR)
    A = q(2) ** S * iv.sqrt(1 + 2 * (1 + q(Fr(1, 2 * S - 3))))   # A_s of the paper
    # T0 check: the algebra constants at orders 3 and 2 are at most 2^m (sum_k <k>^{-2m})^{1/2}
    #           <= 2^m (1 + 2 zeta(2m))^{1/2}, with zeta(6) = pi^6/945 and zeta(4) = pi^4/90; both must be <= A.
    alg3 = 8 * iv.sqrt(1 + 2 * iv.pi ** 6 / 945)
    alg2 = 4 * iv.sqrt(1 + 2 * iv.pi ** 4 / 90)
    assert alg3.b <= A.a and alg2.b <= A.a
    delta = c / (16 * A)
    Ad = A * delta                                             # = c/16
    c1 = c - 4 * Ad                                            # T3 absorption: 3c/4
    beta = c - 2 * Ad                                          # T2 decay rate: 7c/8
    gam = vs - Ad                                              # T7 decay rate of e^{-P}
    gamp = 2 * (1 - vs - Ad)                                   # T8 decay rate of e^{-2tau} e^{2P}
    assert c1.a > 0 and beta.a > 0 and beta.b < 1 and gam.a > 0 and gamp.a > 0
    # T1: ||Z(tau)|| <= z0 < delta, int ||D||_{H^s}^2 <= z0^2 / c  (paper's eq:low-velocity-energy)
    # T3: d/dtau ||dZ||^2 <= (9 A^2 / c1)(||D||^2 + ||Dh||^2) ||dZ||^2  =>  ||dZ|| <= CZ ||dZ(tau0)||
    expo2 = (9 * A ** 2 / c1) * (2 * delta ** 2 / c)
    CZ = iv.exp(expo2 / 2)
    # T2: ||D(r)||_{H^{s-1}} <= CD e^{-beta r}
    CD = delta * (1 + a / (1 - beta))
    # T4: speed v in H^{s-1}
    Cv = 1 + CZ * (a + 2 * A * CD / beta)
    # T5: orbit intercept p in H^{s-1}
    Cp = CZ * (a + 2 * A * CD / beta ** 2)
    # T6: metric intercept lambda_inf in H^{s-1} (coefficient of I'; Delta lambda(tau0) enters with coefficient 1)
    Clam = (2 * vs + 2 * Ad) * Cp + 2 * A * Cv * (a * delta + A * CD ** 2 / (4 * beta ** 2)) + 2 * A * CD * CZ / beta
    # orbit-field bounds of the background at t = a: P = 1/5 + eps cos th + eta cos 2th, Q = eps sin th + eta sin 2th
    e0 = q(eps0)
    osc = iv.sqrt(4 * e0 ** 2 + q(Fr(125, 2)) * (q(lam) * e0) ** 2)   # ||P - 1/5||_{H^3} = ||Q||_{H^3}
    pbar = q(Fr(1, 5))
    Mm = iv.exp(-pbar + A * osc)          # multiplier of e^{-P(tau0)} in H^s
    Mp = iv.exp(2 * pbar + 2 * A * osc)   # multiplier of e^{2P(tau0)} in H^{s-1}
    M1 = iv.exp(pbar + A * osc)           # multiplier of e^{P(tau0)} in H^s
    # T7: transverse position q in H^s
    Cq = Mm * CZ * (1 / gam + Ad / gam ** 2)
    # T8: transverse momentum Pi_inf in H^{s-2}
    Qsup = osc + Mm * delta / gam
    J = 1 / gamp - 1 / (gam + gamp) - gam / (gam + gamp) ** 2
    CPi = M1 + a ** 2 * Mp * (Mm * CZ * (1 / (gamp * (gam + gamp)) + Ad * J / gam ** 2)
                              + 2 * A * Qsup * CZ / gamp ** 2)
    fields = dict(v=Cv, p=Cp, q=Cq, lambda_inf=Clam, Pi_inf=CPi)
    Csum = Cv + Cp + Cq + Clam + CPi
    Cl2 = iv.sqrt(Cv ** 2 + Cp ** 2 + Cq ** 2 + Clam ** 2 + CPi ** 2)
    out = dict(
        eps_range=f"(0, {Fr(eps0)}]", lam=str(Fr(lam)),
        A_s=[down(A), up(A)], algebra_const_bound_m3=up(alg3), algebra_const_bound_m2=up(alg2),
        delta=[down(delta), up(delta)], c=float(CC), c1=[down(c1), up(c1)],
        beta=[down(beta), up(beta)], gamma=[down(gam), up(gam)], gamma_prime=[down(gamp), up(gamp)],
        C_Z=up(CZ), C_D=up(CD), orbit_osc_H3=up(osc), M_minus=up(Mm), M_plus=up(Mp), M_1=up(M1), Q_sup=up(Qsup),
        per_field_upper={k: up(v) for k, v in fields.items()},
        C_tail_sum_norm_upper=up(Csum), C_tail_l2_norm_upper=up(Cl2),
        note="coefficients of I' = a||Delta f||_{H^3}; Delta lambda(tau0) enters lambda_inf with coefficient 1 <= C_tail")
    return out, dict(Csum=Csum, Cl2=Cl2, fields=fields, delta=delta)


def eps0_linear_gains(kmax=400):
    """Exact eps = 0 linearized tail gains per unit I' = a ||f||_{H^3}, mode k, fixed orbit (P = 1/5, Q = 0)."""
    a = mp.mpf(A_RAT)
    g = dict(v=[], p=[], q=[], lambda_inf=[], Pi_inf=[])
    for k in range(0, kmax + 1):
        br = mp.sqrt(1 + k * k)
        if k == 0:
            gv, gp = mp.mpf(1), mp.mpf(0)
            gq = mp.e ** mp.mpf(-0.2)
        else:
            x = k * a
            gv = abs(mp.besselj(0, x)) / br
            gp = abs(mp.besselj(0, x) * (mp.log(x / 2) + mp.euler) - mp.pi / 2 * mp.bessely(0, x)) / br
            gq = mp.e ** mp.mpf(-0.2) * abs(mp.sin(x)) / x
        gPi = mp.e ** mp.mpf(0.2) * abs(mp.cos(k * a)) / br ** 2
        g['v'].append(gv)
        g['p'].append(gp)
        g['lambda_inf'].append(2 * mp.mpf(VSTAR.numerator) / VSTAR.denominator * gp)
        g['q'].append(gq)
        g['Pi_inf'].append(gPi)
    best = {f: (float(max(v)), int(max(range(len(v)), key=lambda i: v[i]))) for f, v in g.items()}
    GP = max(g['v'][k] + g['p'][k] + g['lambda_inf'][k] for k in range(kmax + 1))
    GQ = max(g['q'][k] + g['Pi_inf'][k] for k in range(kmax + 1))
    GP2 = max(mp.sqrt(g['v'][k] ** 2 + g['p'][k] ** 2 + g['lambda_inf'][k] ** 2) for k in range(kmax + 1))
    GQ2 = max(mp.sqrt(g['q'][k] ** 2 + g['Pi_inf'][k] ** 2) for k in range(kmax + 1))
    return dict(
        per_field_max={f: dict(gain=b[0], mode=b[1]) for f, b in best.items()},
        sum_norm_lower=float(mp.sqrt(GP ** 2 + GQ ** 2)),
        l2_norm_lower=float(max(GP2, GQ2)),
        kmax=kmax,
        formulas=dict(
            v="|J0(ka)|/<k> (k = 0: 1)",
            p="|J0(ka)(log(ka/2) + gamma_E) - (pi/2) Y0(ka)|/<k> (k = 0: 0)",
            lambda_inf="2 v* times the p gain (lambda_tau linearizes to 2 v* dV at D = 0)",
            q="e^{-1/5}|sin(ka)|/(ka) (k = 0: e^{-1/5})",
            Pi_inf="e^{1/5}|cos(ka)|/<k>^2"),
        label="exact eps = 0 linearization, evaluated at 40 digits; at eps > 0 a lower bound up to O(eps)")


def composition_checks():
    """P4: each H2C velocity ball lies in the tail region; end-to-end constants C_tail K."""
    rows = []
    h2c = dict(
        e1=dict(eps="1/10000", rho3="0.3181196003280059", r3=Fr(1429, 137438953472000000), K="171025817928.19516"),
        e3=dict(eps="3/10000", rho3="0.9544144861291283", r3=Fr(441, 17179869184000000), K="68183781352.45842"))
    for tag, h in h2c.items():
        const, raw = tail_constants(Fr(h['eps']))
        delta = raw['delta']
        rho = iv.mpf(h['rho3'])
        r3 = q(h['r3'])
        zr = iv.sqrt(rho ** 2 + (q(A_RAT) * r3 / delta) ** 2)     # ||Z(tau0)||/delta, every f in the ball
        rt = delta * iv.sqrt(1 - rho ** 2) / q(A_RAT)               # tail velocity radius
        K = iv.mpf(h['K'])
        rows.append(dict(
            evaluation_amplitude=h['eps'], rho3_upper=float(h['rho3']), r3_exact=str(h['r3']),
            Z_over_delta_on_ball_upper=up(zr), inside_tail_region=bool(zr.b < 1),
            smallness_margin_ratio_lower=down(1 - zr), smallness_margin_abs_lower=down(delta * (1 - zr)),
            tail_velocity_radius_lower=down(rt), r3_over_tail_radius_upper=up(r3 / rt),
            tail_start="tau0 = -log 2, i.e. t = 2: the data slice itself, so no evolution between the ball and the tail start",
            K_upper=float(h['K']),
            C_tail_sum=const['C_tail_sum_norm_upper'], C_tail_l2=const['C_tail_l2_norm_upper'],
            end_to_end_sum_norm_upper=up(raw['Csum'] * K), end_to_end_l2_norm_upper=up(raw['Cl2'] * K)))
    return rows


def v2_quarter_turn():
    """By-product: v2 route 1's quarter-turn composition (lam = 0, same s, v*, a), K_comp from its FINDINGS.md item 18."""
    rows = []
    for eps, K in (("1/10000", "92350000"), ("3/10000", "77640000")):
        const, raw = tail_constants(Fr(eps), lam=Fr(0))
        rows.append(dict(evaluation_amplitude=eps, K_comp_upper_v2=float(K),
                         C_tail_sum=const['C_tail_sum_norm_upper'], C_tail_l2=const['C_tail_l2_norm_upper'],
                         end_to_end_sum_norm_upper=up(raw['Csum'] * iv.mpf(K)),
                         end_to_end_l2_norm_upper=up(raw['Cl2'] * iv.mpf(K))))
    return rows


def main():
    res = dict(
        uniform=tail_constants(Fr(3, 10000))[0],
        at_1e_4=tail_constants(Fr(1, 10000))[0],
        eps_to_0=tail_constants(Fr(1, 10 ** 30))[0],
        eps0_linear_lower_bounds=eps0_linear_gains(),
        composition=composition_checks(),
        v2_quarter_turn_byproduct=v2_quarter_turn(),
        meta=dict(platform=platform.platform(), python=platform.python_version(), mpmath=mpmath.__version__,
                  iv_dps=iv.dps, argv=sys.argv))
    up_f = res['uniform']['per_field_upper']
    lo_f = res['eps0_linear_lower_bounds']['per_field_max']
    res['control_P3'] = dict(
        per_field={f: dict(upper=up_f[f], lower=lo_f[f]['gain'], pass_=bool(up_f[f] > lo_f[f]['gain'])) for f in up_f},
        sum=dict(upper=res['uniform']['C_tail_sum_norm_upper'], lower=res['eps0_linear_lower_bounds']['sum_norm_lower']),
        l2=dict(upper=res['uniform']['C_tail_l2_norm_upper'], lower=res['eps0_linear_lower_bounds']['l2_norm_lower']))
    txt = json.dumps(res, indent=1)
    print(txt)
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'w') as fh:
            fh.write(txt + "\n")


if __name__ == '__main__':
    main()
