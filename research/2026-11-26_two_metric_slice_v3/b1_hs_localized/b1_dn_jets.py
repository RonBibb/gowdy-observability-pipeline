"""Route B1: certified jets of the tangent remainder dn = n_c - n_c^0 (true minus leading unit normal) on the cell.

Mean-value form: n(V) = J V/|V|, Dn(V)[w] = -<n(V), w> nu(V)/|V|, so
    dn = n(V0 + R) - n(V0) = int_0^1 Dn(V0 + tau R)[R] dtau  in  { -<n(V), R> nu(V)/|V| : V in V0 + [R] },
with R = dV the remainder (|R_i| <= rho (H2 sup bound), |d^j R_i| <= rho_j/(2 c1 eps), H2C's remainder jet).
The interval jet of -<n(V), R> nu(V)/|V| with V = V0 + R on each theta-box and delay sub-cell (H2C's boxes) encloses the
jet of dn; reported: sup |d^j dn| (Euclidean), j = 0..3, over the cell and eps in (0, eps_max].

usage: python -B b1_dn_jets.py EPS_MAX CONTROL_JSON > out/dn_jets_e<..>.json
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
from h2c_lib import A_IV, ZERO, iv, ivq, up, trig_jet, remainder_jet  # noqa: E402
from h2_homog import Mode  # noqa: E402

D1C, D2C = Fraction(7849, 5000), Fraction(7859, 5000)
LAM = Fraction(3, 100)


def main(eps_q, ctrl, nsub=8, nbox=1024, n=3):
    t0 = time.time()
    J = json.load(open(ctrl))
    rho_val = iv.mpf(math.nextafter(J["h2_cell"]["rho_max"], math.inf))
    bg = LB.Bg(eps_q, LAM, D1C, D2C, smax=3, mode_cls=Mode)
    e, L = bg.eps, bg.lam
    rder = {j: bg.rho[j] / (2 * bg.c1 * e) for j in range(1, n + 2)}
    sup = [ZERO] * (n + 1)
    TWO_PI = 2 * iv.pi
    D_all = bg.D
    for s_i in range(nsub):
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
            R1 = remainder_jet(rho_val, rder, n)
            R2 = remainder_jet(rho_val, rder, n)
            W1, W2 = V1 + R1, V2 + R2
            g = W1 * W1 + W2 * W2
            assert g.c[0].a > 0
            gm = g.pow(iv.mpf(-1) / 2)              # 1/|V|
            nu1, nu2 = W1 * gm, W2 * gm
            n1, n2 = -nu2, nu1
            dot = n1 * R1 + n2 * R2
            f = dot * gm
            d1, d2 = -(f * nu1), -(f * nu2)
            for j in range(n + 1):
                v = iv.sqrt(d1.der(j) ** 2 + d2.der(j) ** 2)
                sup[j] = iv.mpf(max(sup[j].b, v.b))
    return dict(eps_max=str(eps_q), lam=str(LAM), cell=[str(D1C), str(D2C)], rho_max=float(rho_val.b),
                rho_j_over_2c1eps=[float(up(rder[j])) for j in range(1, n + 1)],
                sup_dn_upper=[float(x.b) for x in sup], wall_seconds=time.time() - t0,
                label="interval-certified (outward-rounded jets, mean-value form, every d in the cell, eps in (0, eps_max])")


if __name__ == "__main__":
    nbox = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    res = main(Fraction(sys.argv[1]), sys.argv[2], nbox=nbox)
    res["nbox"] = nbox
    print(json.dumps(res, indent=1))
