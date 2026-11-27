"""Route H2C: nonlinear H^1 and H^3 radii of the configuration-D inverse on the half-turn cell, and the composition data.

Route 1's method (explicit_constants.py, Background.nonlinear and radius_search; NOTES.md 02:45:35Z), unchanged in
structure, with the two-harmonic background bounds of h2c_lib.Bg on the delay cell (c an interval, upper ends used):
  * alpha, beta: sup B^s norms of the background Riemann variables a+-, b+- on [a, c];
  * xbar, vc, wc, xc, yc: B^s norms of X on the slab and of V - 1/2, W, X, Y at c;
  * Ptil: B^s norm of P_bg - P_h on [a, c].
Configuration D adds lambda_th(a) = -2a <f, U_th(a)> to route 1's configuration-A readings. At fixed initial position
it is linear in f, so its derivative is constant and adds nothing to the variation. The variation bound per unit
||h||_{H^s} on the ball ||f - f_bg||_{H^s} <= r is therefore route 1's O1 + O2 + O3, evaluated on this background,
against b/2 = 1/(2 C_s) with C_s the configuration-D constant of h2c_constants.py. The radius assumes the standard
smoothness of the H^s data-to-solution map (derivative = linearized flow), as route 1.

Usage: python -B h2c_radius.py EPS_MAX out/halfturn_e<EPS>.json > out/radius_e<EPS>.json
       (lam is read from the halfturn JSON; control: python -B h2c_radius.py control)
"""
import json
import math
import os
import platform
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import A_IV, EP0, E5, iv, ivq, up, down, w  # noqa: E402
from explicit_constants import M_alg  # noqa: E402
from r1_common import delta_s  # noqa: E402
from h2_homog import Mode  # noqa: E402

D1C, D2C = Fraction(7849, 5000), Fraction(7859, 5000)
LAM = Fraction(3, 100)


def level_s(bg, s):
    """B^s norms (weights w_s) used by route 1's nonlinear(): two-harmonic versions of Background.level(m)."""
    e, L, c2, D = bg.eps, bg.lam, bg.c2, bg.D
    rho = bg.rho[s]
    S = LB.lin_sum(s, L)
    w1, w2 = w(s, 1), w(s, 2)
    xbar = e * EP0 * iv.sqrt(c2) * S + rho / 2
    vc = e * c2 * (abs(bg.dp1) * w1 + L * abs(bg.dp2) * w2) + rho / 2
    wc = e * c2 * (abs(bg.p1) * w1 + 2 * L * abs(bg.p2) * w2) + rho / 2
    xc = e * EP0 * iv.sqrt(c2) * (abs(iv.sin(D)) * w1 + 2 * L * abs(iv.sin(2 * D)) * w2) + rho / 2
    yc = e * EP0 * iv.sqrt(c2) * (abs(iv.cos(D)) * w1 + 2 * L * abs(iv.cos(2 * D)) * w2) + rho / 2
    return dict(xbar=xbar, vc=vc, wc=wc, xc=xc, yc=yc)


def nonlinear(bg, s, Cs, r):
    """Route 1's Background.nonlinear(s, Cs, r) with two-harmonic inputs; c is the cell interval."""
    e, L = bg.eps, bg.lam
    a = A_IV
    c = bg.c
    Ms = M_alg(s)
    rho = bg.rho[s]
    S = LB.lin_sum(s, L)
    alpha = e * bg.c2 * S + rho
    beta = e * EP0 * iv.sqrt(bg.c2) * S + rho
    L1 = iv.sqrt(4 * beta ** 2 + 2 * alpha ** 2)
    L2 = iv.sqrt(6) * Ms
    lg = iv.mpf(iv.log(bg.c2 / a).b)
    Psi0 = iv.sqrt(2) * a
    D0 = iv.sqrt(2) * a * ivq(r)
    Dstar = iv.mpf(up(2 * D0 * iv.exp((1 + L1) * lg)))
    Dmax = D0 * iv.exp((1 + L1 + Ms / iv.sqrt(2) * Dstar) * lg)
    assert Dmax.b < Dstar.a, "state-difference bootstrap does not close"
    Psimax = Psi0 * iv.exp((1 + L1 + L2 * Dmax) * lg)
    Ximax = L2 * Dmax * Psimax * lg * iv.exp((1 + L1) * lg)
    dPmax = lg * Psimax / iv.sqrt(2)
    dPdiff = lg * Ximax / iv.sqrt(2)
    DPmax = lg * Dmax / iv.sqrt(2)
    EP = (iv.exp(Ms * DPmax) - 1) / Ms
    Lv = level_s(bg, s)
    xbar, vc, wc, xc, yc = Lv["xbar"], Lv["vc"], Lv["wc"], Lv["xc"], Lv["yc"]
    Ptil = e * (w(s, 1) + L * w(s, 2)) + lg * rho / 2
    m_emP = iv.exp(-iv.log(EP0)) * iv.sqrt(bg.c2) * iv.exp(Ptil)
    m_eP_c = EP0 / iv.sqrt(bg.c1) * iv.exp(Ptil)
    r2 = iv.sqrt(2)
    cinv = 1 / bg.c1
    O1 = lg * Ximax / r2 + Ximax * cinv
    mbg = iv.sqrt(wc ** 2 + vc ** 2 + yc ** 2 + xc ** 2)
    O3 = (2 * cinv) * (Ximax / (2 * r2) + Ms * Psimax * Dmax / 2 + mbg * Ximax / r2)
    DQ = lg * m_emP * (Ms * EP * (Psimax / r2 + (xbar + Ms * Dmax / r2) * dPmax) + Ximax / r2
                       + Ms * (Dmax / r2) * dPmax + xbar * dPdiff)
    dDQ = cinv * (Ms * EP * (Psimax / r2 + (yc + Ms * Dmax / r2) * dPmax) + Ximax / r2
                  + Ms * (Dmax / r2) * dPmax + yc * dPdiff)
    m_ePPth = m_eP_c * wc * cinv
    O2 = m_eP_c * DQ + r2 * (m_ePPth * DQ + dDQ)
    total = O1 + O2 + O3
    b_half = 1 / (2 * iv.mpf(Cs))
    return {"s": s, "r": str(r), "M_s": up(Ms), "Lambda1": up(L1), "Lambda2": up(L2), "Delta_max": up(Dmax),
            "Psi_max": up(Psimax), "Xi_max": up(Ximax), "O1": up(O1), "O2": up(O2), "O3": up(O3),
            "variation_upper": up(total), "variation_over_r_upper": up(total / ivq(r)),
            "b_half_lower": down(b_half), "below_b_half": bool(total.b < b_half.a)}


def radius_search(bg, s, Cs):
    """Route 1's bisection (to 0.1%) for the largest r with variation <= b/2."""
    lo, hi = Fraction(0), None
    r = Fraction(1, 10 ** 6)
    best = None
    for _ in range(120):
        try:
            res = nonlinear(bg, s, Cs, r)
            ok = res["below_b_half"]
        except AssertionError:
            ok = False
        if ok:
            best = (r, res)
            lo = r
            r = r * 2 if hi is None else (lo + hi) / 2
        else:
            hi = r
            r = (lo + hi) / 2
        if hi is not None and lo > 0 and (hi - lo) / hi < Fraction(1, 1000):
            break
    return best


def input_factor_route1(bg):
    """Route 1's F: I <= F ||Delta f||_{H^3} + |Delta lambda(a,0)| through lambda_th(a) = -2 (f1 W(a) + f2 Y(a)),
    with two-harmonic B^2 multiplier norms of W(a), Y(a)."""
    e, L = bg.eps, bg.lam
    S2 = LB.lin_sum(2, L)
    mW = A_IV * e * S2
    mY = A_IV * e * E5 * S2 * iv.exp(e * (w(2, 1) + L * w(2, 2)))
    F = A_IV + (iv.pi / iv.sqrt(3) + iv.sqrt(2)) * 2 * iv.sqrt(mW ** 2 + mY ** 2)
    return up(F)


def control():
    """Configuration A at the quarter turn with route 1's C_1, C_3: the radii must reproduce route 1's."""
    import explicit_constants as R1
    ref = json.load(open(os.path.join(R1.__file__.rsplit("/", 1)[0], "explicit_constants.json")))
    rows = []
    for run in ref["primary"]:
        eps_q = Fraction(run["eps"])
        D = iv.pi / 4
        bg = LB.Bg(eps_q, 0, D, D, smax=3, mode_cls=Mode)
        row = dict(eps=run["eps"])
        for s in (1, 3):
            Cs = [L_ for L_ in run["linear"]["levels"] if L_["m"] == s][0]["C_m_upper"]
            best = radius_search(bg, s, Cs)
            row[f"s{s}"] = dict(radius_h2c=float(best[0]), radius_route1=run[f"nonlinear_s{s}"][f"radius_H{s}_lower"],
                                L_h2c=best[1]["variation_over_r_upper"],
                                L_route1=run[f"nonlinear_s{s}"]["detail"]["variation_over_r_upper"])
        rows.append(row)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "control":
        print(json.dumps(dict(control=control(), wall_seconds=time.time() - t0), indent=1))
        raise SystemExit(0)
    eps_q = Fraction(sys.argv[1])
    lin = json.load(open(sys.argv[2]))
    C = lin["method_b"]["C_upper"]
    lam = Fraction(lin.get("lam", str(LAM)))
    bg = LB.Bg(eps_q, lam, D1C, D2C, smax=3, mode_cls=Mode)
    out = dict(eps_max=str(eps_q), lam=str(lam), cell=[str(D1C), str(D2C)], C_used=C, evaluation_amplitude=str(eps_q),
               radii_certified_at=f"eps = {eps_q} only (b_s = 1/C_s(eps) at this eps)",
               family_wide_scaling="see out/family_wide.json (h2c_family.py)",
               M_s={s: up(M_alg(s)) for s in (1, 2, 3)})
    for s in (1, 3):
        best = radius_search(bg, s, C[s])
        out[f"nonlinear_s{s}"] = ({"certified": True, f"radius_H{s}_lower": float(best[0]), "r_exact": str(best[0]),
                                   "detail": best[1], "b": 1 / C[s], "L_s_upper": best[1]["variation_over_r_upper"]}
                                  if best else {"certified": False})
    out["input_factor_F_route1"] = input_factor_route1(bg)
    out["wall_seconds"] = time.time() - t0
    out["meta"] = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, argv=sys.argv[1:])
    print(json.dumps(out, indent=1))
