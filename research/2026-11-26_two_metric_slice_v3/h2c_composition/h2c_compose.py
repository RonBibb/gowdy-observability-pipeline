"""Route H2C: the s = 3 composition with prop:low-velocity-difference at the half turn (DERIVATION_H2C.md section 8).

Inputs: out/halfturn_e<EPS>.json (C_3, configuration D), out/radius_e<EPS>.json (r_3), H2's tail certificate
(sup rho_3 on (0, eps0] at lam = 3/100). Outward-rounded intervals. Output: out/composition.json.

    I <= a ||Delta f||_{H^3} + ||Delta lambda(a)||_{H^3},
    ||Delta lambda(a)||_{H^3} <= |Delta lambda(a, 0)| + (pi/sqrt3 + sqrt2) ||Delta lambda_th(a)||_{H^2},
    ||Delta f||_{H^3} <= 2 C_3 ||Delta O||_R on the ball (segment argument, derivative variation <= b/2),
so I <= K ||Delta O||_R + |Delta lambda(2, 0)| with K = 2 a C_3 + pi/sqrt3 + sqrt2, because Delta lambda_th(a) is one
of configuration D's readings. Tail region: ||Delta f||_{H^3} < delta_3 (1 - rho_3^2)^{1/2} / a, since
Delta Z(tau0) = (-a Delta f_1, 0, -a Delta f_2, 0) is orthogonal to Z_bg(tau0) = (0, W, 0, Y) in H^3.

Usage: python -B h2c_compose.py > out/composition.json
"""
import json
import os
import platform
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2c_lib  # noqa: E402,F401   (sets the paths and iv precision)
import mpmath  # noqa: E402
from r1_common import delta_s, iv, ivq, up, down  # noqa: E402

TAIL = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2_two_harmonic_cert/out/tail_lam0.03.json"


def main():
    tail = json.load(open(TAIL))
    rows = []
    a = ivq(2)
    k_lam = iv.pi / iv.sqrt(3) + iv.sqrt(2)
    d3 = delta_s(3, Fraction(1, 2))
    for tag, eps_q in (("1e-4", "1/10000"), ("3e-4", "3/10000")):
        lin = json.load(open(os.path.join(HERE, "out", f"halfturn_e{tag}.json")))
        rad = json.load(open(os.path.join(HERE, "out", f"radius_e{tag}.json")))
        C3 = iv.mpf(lin["method_b"]["C_upper"][3])
        K = 2 * a * C3 + k_lam
        Kr1 = 2 * iv.mpf(rad["input_factor_F_route1"]) * C3
        rng = [r for r in tail["ranges"] if r["eps0"] == eps_q][0]
        famp = os.path.join(HERE, "out", "family_wide.json")
        fam_row = None
        if os.path.exists(famp):
            fam_row = [r for r in json.load(open(famp))["rows"] if r["eps_interval"] == f"(0, {eps_q}]"][0]
        rho3 = iv.mpf(rng["s=3"]["box_rho_upper"])
        rt = d3 * iv.sqrt(1 - rho3 ** 2) / a
        r3 = Fraction(rad["nonlinear_s3"]["r_exact"])
        r1 = Fraction(rad["nonlinear_s1"]["r_exact"])
        rows.append(dict(
            evaluation_amplitude=eps_q, C3_upper=float(C3.b), K_upper=up(K), K_route1_form_upper=up(Kr1),
            rho3_upper=float(rho3.b), delta3_lower=down(d3), tail_radius_H3_lower=down(rt),
            nonlinear_radius_H3_lower=float(r3), nonlinear_radius_H3_exact=str(r3),
            nonlinear_radius_H1_lower=float(r1), ball_radius_H3=float(min(r3, Fraction(down(rt)))),
            binding="nonlinear radius" if r3 < Fraction(down(rt)) else "tail radius",
            family_wide=(dict(status="certified (out/family_wide.json, h2c_family.py)",
                              C3=fam_row["C_family_statement"][3], K=fam_row["composition"]["K_family"],
                              ball=fam_row["composition"]["ball"],
                              radius_H3=fam_row["radius"]["s3"]["statement"], radius_H1=fam_row["radius"]["s1"]["statement"])
                         if fam_row else dict(status="unverified", see="DERIVATION_H2C.md section 11")),
            eps_C3_at_evaluation_amplitude_upper=float(up(ivq(eps_q) * C3))))
    out = dict(statement=("At each evaluation amplitude eps (the family-wide form, for every eps' in (0, eps], is in "
                          "rows[*].family_wide when out/family_wide.json exists): For two solutions with the background's initial orbit position, velocities in the "
                          "momentum-constraint subspace within r_3(eps) of the background in H^3, configuration-D data "
                          "O = ((P, Q)(c), lambda_th(c), lambda_th(a)) with c = 2 + d, d in [7849/5000, 7859/5000], "
                          "and anchor lambda(2, 0): ||Delta(v, p, q, lambda_inf, Pi_inf)||_{H^2 x H^2 x H^3 x H^2 x H^1} "
                          "<= C_tail [K(eps) ||Delta O||_R + |Delta lambda(2, 0)|], ||Delta O||_R = "
                          "||Delta(P, e^{P_bg(c)} Q)(c)||_{H^4} + ||Delta lambda_th(c)||_{H^3} + ||Delta lambda_th(a)||_{H^3}."),
               C_tail="symbolic: the Lipschitz constant of prop:low-velocity-difference (s = 3, v* = 1/2, tau0 = -log 2) "
                      "on the delta_3-ball; low_velocity_tail.tex gives no value; independent of eps",
               rows=rows, tail_source=TAIL,
               meta=dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
