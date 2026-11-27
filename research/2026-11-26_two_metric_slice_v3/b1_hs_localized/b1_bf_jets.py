"""Route B1F (wave D): certified jets of the tangent remainder dn = n_c - n_c^0 at the frozen point (lam = 3/100,
eps = 1e-4, d = pi/2) with the explicit second-order background of b1_bf_second_order.py.

U_th(c)/eps = V0 + Delta, Delta = eps V2 + R3, V2 explicit (interval Fourier coefficients), |d^j R3_i| <= box_j (the
remainder beyond second order). Mean-value form as in b1_dn_jets.py / b1_qb_transfer.py:
    dn = n(V0 + Delta) - n(V0) = int_0^1 Dn(V0 + tau Delta)[Delta] dtau in { -<n(W), Delta> nu(W)/|W| : W in V0 + [0,1] Delta },
n(V) = J V/|V|, nu = V/|V|; interval Taylor jets (H2C's TJ) on 1024 theta-boxes. Also the jets |d^j nu_c| of the true
tangent on V0 + [0,1] Delta (they bound the leading and the true tangent), which enter the transfer bounds as N^(j).
usage: python -B b1_bf_jets.py out/bf_second_order_pi2.json > out/bf_jets_pi2.json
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
from h2c_lib import A_IV, E5, ZERO, iv, ivq, up, down, trig_jet, remainder_jet, unit_vector_bounds, TJ  # noqa: E402
from h2_homog import Mode  # noqa: E402

LAM = Fraction(3, 100)
EPS = Fraction(1, 10000)


def ivj(pair):
    return iv.mpf([math.nextafter(pair[0], -math.inf), math.nextafter(pair[1], math.inf)])


def main(so_json, nbox=1024, n=3):
    t0 = time.time()
    SO = json.load(open(so_json))
    D = iv.pi / 2
    bg = LB.Bg(EPS, LAM, D, D, smax=3, mode_cls=Mode)
    e, L = bg.eps, bg.lam
    A1, _ = bg.m1.at(D)
    A2, _ = bg.m2.at(D)
    C = A_IV + D
    EPc = E5 * iv.sqrt(2 / C)
    Bc = EPc * iv.cos(D)
    B2 = EPc * iv.cos(2 * D)
    P2 = {int(m): ivj(v) for m, v in SO["P2_cos_coefficients_at_c"].items()}
    Q2 = {int(m): ivj(v) for m, v in SO["Q2_sin_coefficients_at_c"].items()}
    box = {int(m): iv.mpf(math.nextafter(v["box_jet_bound_V_units"], math.inf))
           for m, v in SO["remainder_beyond_second_order"].items()}
    rder = {j: box[j] for j in range(1, n + 1)}
    sup = [ZERO] * (n + 1)
    supD = [ZERO] * (n + 1)
    nu_sup = [ZERO] * n
    gmin = mpmath.inf
    TWO_PI = 2 * iv.pi
    tau = iv.mpf([0, 1])
    for k in range(nbox):
        X = iv.mpf([(TWO_PI * k / nbox).a, (TWO_PI * (k + 1) / nbox).b])
        V1 = trig_jet("sin", 1, X, n) * (-A1) + trig_jet("sin", 2, X, n) * (-2 * L * A2)
        V2 = trig_jet("cos", 1, X, n) * Bc + trig_jet("cos", 2, X, n) * (2 * L * B2)
        # eps V2 (explicit second order)
        S1 = TJ([ZERO] * (n + 1))
        S2 = TJ([ZERO] * (n + 1))
        for m in (1, 2, 3, 4):
            S1 = S1 + trig_jet("sin", m, X, n) * (-m * P2[m])
            S2 = S2 + trig_jet("cos", m, X, n) * (m * Q2[m])
        P1c = trig_jet("cos", 1, X, n) * A1 + trig_jet("cos", 2, X, n) * (L * A2)
        Q1th = trig_jet("cos", 1, X, n) * iv.cos(D) + trig_jet("cos", 2, X, n) * (2 * L * iv.cos(2 * D))
        S2 = (S2 + P1c * Q1th) * EPc
        R1 = S1 * e + remainder_jet(box[0], rder, n)
        R2 = S2 * e + remainder_jet(box[0], rder, n)
        # dn by the mean-value form
        W1, W2 = V1 + R1 * tau, V2 + R2 * tau
        g = W1 * W1 + W2 * W2
        assert g.c[0].a > 0
        gm = g.pow(iv.mpf(-1) / 2)
        nu1, nu2 = W1 * gm, W2 * gm
        n1, n2 = -nu2, nu1
        f = (n1 * R1 + n2 * R2) * gm
        d1, d2 = -(f * nu1), -(f * nu2)
        for j in range(n + 1):
            v = iv.sqrt(d1.der(j) ** 2 + d2.der(j) ** 2)
            sup[j] = iv.mpf(max(sup[j].b, v.b))
            vD = iv.sqrt(R1.der(j) ** 2 + R2.der(j) ** 2)
            supD[j] = iv.mpf(max(supD[j].b, vD.b))
        # jets of the unit tangent on W = V0 + [0,1] Delta: they bound both n_c^0 (tau = 0) and n_c (tau = 1)
        ub = unit_vector_bounds(W1, W2, n)
        gmin = min(gmin, float(ub["g0"].a))
        for j in range(n):
            nu_sup[j] = iv.mpf(max(nu_sup[j].b, ub["nu"][j].b))
    return dict(point=dict(lam="3/100", eps="1/10000", d="pi/2"), nbox=nbox, second_order_json=so_json,
                box_jet_bound_V_units=[float(up(box[j])) for j in range(n + 1)],
                sup_Delta_upper=[float(up(x)) for x in supD],
                sup_dn_upper=[float(up(x)) for x in sup],
                N_nu_c_upper=[float(up(x)) for x in nu_sup],
                min_V_sq_lower=gmin, wall_seconds=time.time() - t0,
                label="interval-certified (explicit second-order background, remainder beyond second order bounded "
                      "through H2C's B^m bootstrap; mean-value form; outward-rounded TJ jets on 1024 theta-boxes)")


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
