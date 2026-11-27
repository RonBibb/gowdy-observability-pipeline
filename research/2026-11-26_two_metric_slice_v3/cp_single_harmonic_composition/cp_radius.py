"""Route CP: explicit H^1 radius of RS's nonlinear corollary, and the s = 3 radius as a function of b_3, at the exact
single-harmonic half turn (route 1's background, d = pi/2, configuration D, fixed orbit, common anchor).

C1_STEP Theorem 4 / Lemma C1 part 3: sup over B_r(f_bg) of ||DO_D(f) - DO_D(f_bg)|| <= var(r) = r Phi(r), route 1's
O1 + O2 + O3 with valid background inputs (lambda_th(a) is linear at fixed orbit and adds nothing). The background
inputs are h2c_lib.Bg at lam = 0 and the point delay pi/2 (route 1's B^m bootstrap, bit for bit at lam = 0).
  r_1: the largest r (route 1's bisection, 0.1%) with var(r) <= b/2, b = RS's order-1 floor (C1W's R_D norm);
       checked again with Phi enclosed over [0, r_1] (h2c_family.phi_per_r).
  r_3(b_3): Phi_3* = sup over r in [0, r_cap] of var(r)/r; then r_3(b_3) >= min(r_cap, b_3/(2 Phi_3*)) for every b_3 > 0.

Usage: python -B cp_radius.py > out/cp_radius.json
"""
import json
import os
import platform
import sys
import time
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import iv, ivq, up, down  # noqa: E402
from h2c_radius import nonlinear, radius_search  # noqa: E402
from h2c_family import phi_per_r, bootstrap_margin  # noqa: E402
from h2_homog import Mode  # noqa: E402

B_RS = {Fraction(3, 10000): Fraction(16476, 10000), Fraction(1, 10000): Fraction(30696, 10000)}  # b = beta eps^2
BETA3 = [Fraction(1, 2), Fraction(1), Fraction(2), Fraction(3), Fraction(41635, 10000)]


def float_down(fr):
    import math
    x = float(fr)
    if Fraction(x) > fr:
        x = math.nextafter(x, -math.inf)
    return x


def main():
    t0 = time.time()
    out = dict(setting="single harmonic (lam = 0), d = pi/2 exactly, configuration D, fixed orbit, common anchor",
               rows=[])
    D = iv.pi / 2
    for eps_q in (Fraction(3, 10000), Fraction(1, 10000)):
        bg = LB.Bg(eps_q, 0, D, D, smax=3, mode_cls=Mode)
        b = B_RS[eps_q] * eps_q ** 2
        Cs_up = float(up(1 / ivq(b)))
        best = radius_search(bg, 1, Cs_up)
        r1, det = best
        # second certificate of the same radius: Phi enclosed over [0, r_1]
        Phi1 = phi_per_r(bg, 1, r1)
        ok_phi = bool((ivq(r1) * Phi1).b <= (ivq(b) / 2).a)
        bm = bootstrap_margin(bg, 1, r1)
        # s = 3: Phi_3* on [0, r_cap] for three caps (stability), radius as a function of b_3
        caps = [Fraction(1, 10 ** 9), Fraction(1, 10 ** 10), Fraction(1, 10 ** 12)]
        phis = {str(rc): float(up(phi_per_r(bg, 3, rc))) for rc in caps}
        rcap = caps[0]
        Phi3 = phi_per_r(bg, 3, rcap)
        table = []
        for beta in BETA3:
            b3 = beta * eps_q ** 2
            r3 = ivq(b3) / (2 * Phi3)
            r3v = min(float(down(r3)), float(rcap))
            K = 4 / ivq(b3) + iv.pi / iv.sqrt(3) + iv.sqrt(2)
            table.append(dict(b3_over_eps2=str(beta), b3=float(b3), r3_lower=r3v, K_upper=float(up(K))))
        out["rows"].append(dict(
            eps=str(eps_q), b=str(b), b_over_eps2=str(B_RS[eps_q]),
            rstar_bootstrap=[float(up(bg.rs[m])) for m in sorted(bg.rs)],
            r1_exact=str(r1), r1_lower=float_down(r1),
            r1_detail=det, r1_check_with_Phi_interval=ok_phi, Phi1_upper=float(up(Phi1)),
            bootstrap_margin_Dstar_over_Dmax=bm,
            Phi3_by_cap=phis, Phi3_star_upper=float(up(Phi3)), r_cap=str(rcap),
            r3_of_b3="r_3(b_3) >= min(r_cap, b_3 / (2 Phi3*)) for every b_3 > 0",
            r3_table=table))
        print(json.dumps(dict(eps=str(eps_q), r1=float(r1), L1=det["variation_over_r_upper"], ok=ok_phi,
                              Phi3=phis)), file=sys.stderr, flush=True)
    out["wall_seconds"] = time.time() - t0
    out["meta"] = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps,
                       code=dict(h2c_lib=H2C + "/h2c_lib.py", h2c_radius=H2C + "/h2c_radius.py",
                                 h2c_family=H2C + "/h2c_family.py"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
