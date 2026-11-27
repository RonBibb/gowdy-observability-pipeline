"""Route H2C: explicit configuration-D constants C_0..C_3, nonlinear radii and the s = 3 composition at the half turn.

DERIVATION_H2C.md gives every formula. Method (b) is route 2's section-8 induction (Z^(s) = d_th^s Z) made explicit:
    kappa ||gamma_s|| <= G (E_c^r_s + d2 sum_j C(s,j) K^(j) E^_{s-j}) + I_s,
    sqrt(a/c) ||d^s f|| <= G ||gamma_s|| + G (E_c^r_s + d2 sum_j C(s,j) K^(j) E^_{s-j}),
with kappa = lhs - RHS and G = B + RHS from H2's certified cell (homogeneous reference, configuration D), E_c^r_s the
terminal energy of the remainder data (Leibniz in n_c, beta_nu, omega_t(c)), I_s the initial reading at level s
(Leibniz in nu_a, 1/|U_th(a)|; configuration D only) and E^_m the sup-in-time level-m energy. Configuration A
(route 1's control) uses route 1's flat reference (B = 2, kappa = kappa_free - (G - 2)) and no I_s.

Usage (pinned shell, from this folder):
  python -B h2c_constants.py control            > out/control_quarter_turn.json
  python -B h2c_constants.py cellD EPS_MAX LAM d1 d2 SPLIT0 N0 GOAL > out/cellD_....json   (another cell; lam = 0 control)
  python -B h2c_constants.py halfturn EPS_MAX [LAM [GOAL]] > out/halfturn_e<EPS>.json  (EPS_MAX = 1/10000 or 3/10000;
      LAM defaults to 3/100, the certified cell of the task; GOAL is H2's kappa refinement goal, default 9/20)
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
from h2c_lib import A_IV, EP0, E5, ZERO, iv, ivq, up, down, w  # noqa: E402
import explicit_constants as R1  # noqa: E402   route 1 (read-only, python -B)
from r1_common import delta_s  # noqa: E402
import h2_cert as H2  # noqa: E402              frozen copy of route H2's certificate (inputs/)
from h2_homog import Mode  # noqa: E402

D1C, D2C = Fraction(7849, 5000), Fraction(7859, 5000)
LAM = Fraction(3, 100)
SMAX = 3


def V(x=0, y=0, z=0):
    return [iv.mpf(x), iv.mpf(y), iv.mpf(z)]


def vadd(*vs):
    return [sum((v[i] for v in vs), ZERO) for i in range(3)]


def vmul(v, s):
    return [x * s for x in v]


def vup(v):
    return [float(up(x)) for x in v]


def induction(P, smax=SMAX):
    """Method (b). P: dict of certified scalar bounds (intervals; upper ends used except kappa, lower end).
    Every bound is a 3-vector of coefficients of (||V(c)||_{H^{s+1}}, ||dlambda_th(c)||_{H^s}, ||dlambda_th(a)||_{H^s})."""
    G, kap, conf = P["G"], P["kappa"], P["config"]
    sc = iv.sqrt(P["c2"] / A_IV)
    sa = iv.sqrt(A_IV / P["c1"])
    inv2c = 1 / (2 * P["c1"])
    N = [iv.mpf(1)] + list(P["N"])            # N[0] = |nu_c| = 1
    mu, U, Omt, Omth, K = P["mu"], P["U"], P["Omt"], P["Omth"], P["K"]
    qmax = P["qmax"]
    WU = [sum((math.comb(r, q) * Omth[q] * U[r - q] for q in range(r + 1)), ZERO) for r in range(smax + 1)]
    phi = [V(sum((math.comb(i, r) * (U[r] + WU[r]) for r in range(i + 1)), ZERO), inv2c, 0) for i in range(smax + 1)]
    b = [vadd(*[vmul(phi[i], math.comb(k, i) * mu[k - i]) for i in range(k + 1)]) for k in range(smax + 1)]
    g, F, Eh, C, rows = [], [], [], [], []
    for s in range(smax + 1):
        if s == 0:
            if P.get("max_early"):
                y0 = P["Y0_route1"]
                Ec = V(y0, y0, 0)
            else:
                Ec = vadd(V(qmax + inv2c + Omt[0], 0, 0), b[0])
        else:
            yr = vadd(*[vmul(g[s - j], math.comb(s, j) * N[j]) for j in range(1, s + 1)],
                      *[vmul(b[s - j], math.comb(s, j) * N[j]) for j in range(0, s + 1)],
                      V(inv2c + sum((math.comb(s, j) * Omt[j] for j in range(s + 1)), ZERO), 0, 0))
            Ec = vadd(V(qmax, 0, 0), yr)
        Fo = vadd(V(), *[vmul(Eh[s - j], P["d2"] * math.comb(s, j) * K[j]) for j in range(1, s + 1)])
        R = vmul(vadd(Ec, Fo), G)
        if conf == "D":
            I = vadd(V(0, 0, sum((math.comb(s, j) * P["mua"][j] for j in range(s + 1)), ZERO) / (2 * A_IV)),
                     *[vmul(F[s - j], math.comb(s, j) * P["Na"][j - 1]) for j in range(1, s + 1)])
            I = vmul(I, sa)
            gs = vmul(vadd(R, I), 1 / kap)
        else:
            I = V()
            gs = vmul(R, 1 / kap)
        Fs = vmul(vadd(vmul(gs, G), R), sc)
        Es = vadd(vmul(gs, G), R)
        g.append(gs)
        F.append(Fs)
        Eh.append(Es)
        per_type = [iv.sqrt(sum((math.comb(s, i) * F[i][t] ** 2 for i in range(s + 1)), ZERO)) for t in range(3)]
        Cs = max(float(up(x)) for x in per_type)
        C.append(Cs)
        rows.append(dict(s=s, C_s_upper=Cs, C_s_per_reading_upper=vup(per_type), gamma_s_coef_upper=vup(gs),
                         dsf_coef_upper=vup(Fs), terminal_energy_coef_upper=vup(Ec), forcing_coef_upper=vup(Fo),
                         initial_coef_upper=vup(I), b_s_coef_upper=vup(b[s])))
    return C, rows


def fl(x):
    return float(up(x)) if isinstance(x, mpmath.ctx_iv.ivmpf) else float(x)


def background_table(bg, smax=SMAX):
    U, Omt, Omth, K = [], [], [], [ZERO]
    for j in range(smax + 1):
        q = bg.at_c(j)
        U.append(q["U"])
        Omt.append(q["Om_t"])
        Omth.append(q["Om_th"])
    for j in range(1, smax + 1):
        K.append(bg.K_j(j)["K"])
    return U, Omt, Omth, K


# ------------------------------------------------------------------ control: configuration A at the quarter turn
def control(eps_q="1/10000"):
    t0 = time.time()
    out = {}
    # C1: B^m bootstrap at lam = 0 against route 1's rstar(m)
    r1 = R1.Background(1, 2, Fraction(1, 5), Fraction(eps_q), "quarter")
    c_q = r1.c
    c1_rows = []
    for m in range(5):
        mine = LB.rstar_two(m, ivq(eps_q), ivq(0), c_q)
        theirs = r1.rstar(m)
        c1_rows.append(dict(m=m, rstar_h2c=fl(mine), rstar_route1=fl(theirs), identical=bool(mine.a == theirs.a and
                                                                                               mine.b == theirs.b)))
    out["C1_bootstrap_lam0_vs_route1"] = c1_rows
    # C2: level 0 from route 1's own Background, levels >= 1 by method (b)
    lin = r1.linear_constants(3)
    L0 = r1.level0_sup()
    kfree = iv.mpf(lin["kappa_free_lower"])
    G0 = 2 * iv.exp(2 * L0["K"] * r1.d)
    kap0 = kfree - (G0 - 2)
    D = r1.d
    bg = LB.Bg(eps_q, 0, D, D, smax=SMAX, mode_cls=Mode)
    U, Omt, Omth, K = background_table(bg)
    # level-0 entries exactly as route 1's level0_sup (slab vbar, xbar), so that C_0 is reproduced
    rs = bg.eps ** 2 * r1.rstar(0)
    vbar = bg.eps * r1.c * 1 + rs / 2
    xbar = bg.eps * EP0 * iv.sqrt(r1.c) + rs / 2
    U[0] = iv.mpf(((iv.mpf(1) / 2 + vbar + xbar) / r1.c).b)
    Omt[0] = Omth[0] = iv.mpf((xbar / r1.c).b)
    mU = bg.eps * (r1.mL - bg.eps * r1.rstar(0) / 2) / r1.c
    # terminal jets: V = U_th(c)/eps, leading (-p1(c) sin, e^{P_h(c)} cos d cos), remainder rho_0/(2 c eps) per component
    rho_val = bg.rho[0] / (2 * bg.c1 * bg.eps)
    tb = LB.terminal_bounds(bg, rho_val, nsub=1, nbox=1024)
    mu = [iv.mpf((1 / mU).b)] + [x / bg.eps for x in tb["mu_tilde"][1:]]
    P = dict(config="A", G=G0, kappa=kap0, c1=bg.c1, c2=bg.c2, d2=D, qmax=iv.mpf(max(1.0, float(up(1 / D)))),
             N=tb["nu"], mu=mu, U=U, Omt=Omt, Omth=Omth, K=K, max_early=False)
    Cb, rows_b = induction(P)
    P_me = dict(P, max_early=True, Y0_route1=L0["Y"])
    Cme, rows_me = induction(P_me)
    route1_C = [L_["C_m_upper"] for L_ in lin["levels"]]
    out["C2_config_A_quarter_turn"] = dict(
        eps=eps_q, route1_C=route1_C, method_b_C=Cb, method_b_C_max_early_level0=Cme,
        C0_identical_to_route1_max_early=bool(abs(Cme[0] - route1_C[0]) <= 1e-9 * route1_C[0]),
        ratio_method_b_over_route1=[Cb[s] / route1_C[s] for s in range(4)],
        kappa_free_lower=float(kfree), G0_upper=fl(G0), kappa0_lower=float(down(kap0)), Y0_route1_upper=fl(L0["Y"]),
        mu_c_upper=[fl(x) for x in mu], N_nu_c_upper=[fl(x) for x in tb["nu"]], min_U_over_eps_jets=float(tb["min_V_lower"]),
        min_U_over_eps_route1=float(down(mU / bg.eps)), U=[fl(x) for x in U], Om_t=[fl(x) for x in Omt],
        Om_th=[fl(x) for x in Omth], K=[fl(x) for x in K], rows=rows_b)
    out["C3_jets_quarter_turn"] = dict(N_nu_c_upper=[fl(x) for x in tb["nu"]],
                                       note="near-circle tangent: sup |d nu_c| should be close to 1")
    out["wall_seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------ configuration D on the half-turn cell
def h2_cell(eps_q, lam, goal, d1=D1C, d2=D2C, split0=True):
    return H2.cell(d1, d2, 8, Fraction(eps_q), lam, split0, goal)


def halfturn(eps_q, lam=LAM, goal=Fraction(9, 20), nbox_c=1024, nbox_a=2048, d1=D1C, d2=D2C, split0=True):
    """goal: H2's theta-box refinement goal for kappa_D (9/20 as in H2's final pi/2 cells; H2's lam scan used 3/20).
    d1, d2, split0: another configuration-D cell (used only for the lam = 0 control on route 2's cell)."""
    t0 = time.time()
    cellr = h2_cell(eps_q, lam, goal, d1, d2, split0)
    assert cellr["holds"], "H2 cell does not hold"
    ki = cellr["kappa_info"]
    lhs = iv.mpf(math.nextafter(cellr["lhs_lower"], -math.inf))
    rhs = iv.mpf(math.nextafter(cellr["rhs_upper"], math.inf))
    B = iv.exp(iv.mpf(1) / 2)
    G0 = B + rhs
    kap = lhs - rhs
    bg = LB.Bg(eps_q, lam, d1, d2, smax=SMAX, mode_cls=Mode)
    U, Omt, Omth, K = background_table(bg)
    rho_val = iv.mpf(math.nextafter(ki["rho_max"], math.inf))
    tb = LB.terminal_bounds(bg, rho_val, nsub=8, nbox=nbox_c)
    ib = LB.initial_bounds(eps_q, lam, nbox=nbox_a)
    mU_h2 = iv.mpf(math.nextafter(ki["min_U_over_eps_lower"], -math.inf))
    mUa_h2 = iv.mpf(math.nextafter(ki["min_Ua_over_eps_lower"], -math.inf))
    mu_t = list(tb["mu_tilde"])
    mu_t[0] = iv.mpf(min(mu_t[0].b, (1 / mU_h2).b))
    mua_t = list(ib["mu_tilde"])
    mua_t[0] = iv.mpf(min(mua_t[0].b, (1 / mUa_h2).b))
    e = bg.eps
    P = dict(config="D", G=G0, kappa=kap, c1=bg.c1, c2=bg.c2, d2=ivq(d2), qmax=iv.mpf(max(1.0, float(up(1 / ivq(d1))))),
             N=tb["nu"], mu=[x / e for x in mu_t], U=U, Omt=Omt, Omth=Omth, K=K,
             Na=ib["nu"], mua=[x / e for x in mua_t])
    C, rows = induction(P)
    out = dict(
        eps_max=str(eps_q), lam=str(lam), cell=[str(d1), str(d2)], split0=split0, evaluation_amplitude=str(eps_q),
        background_enclosures_valid_on=f"(0, {eps_q}]",
        constants_certified_at=f"eps = {eps_q} only: 1/|U_th(c)| and 1/|U_th(a)| are the uniform jets of U_th/eps "
                               "divided by this eps",
        family_wide_scaling="see out/family_wide.json (h2c_family.py)",
        h2_cell=dict(holds=cellr["holds"], ratio_lower=cellr["ratio_lower"], kappa_D_lower=cellr["kappa_D_lower"],
                     lhs_lower=cellr["lhs_lower"], rhs_upper=cellr["rhs_upper"], D1_upper=cellr["D1_upper"],
                     D0r_upper=cellr["D0r_upper"], rho_max=ki["rho_max"], rho_a=ki["rho_a"],
                     min_U_over_eps_lower=ki["min_U_over_eps_lower"], min_Ua_over_eps_lower=ki["min_Ua_over_eps_lower"]),
        G0_upper=fl(G0), kappa_lower=float(down(kap)), B_upper=fl(B),
        rstar=[fl(bg.rs[m]) for m in sorted(bg.rs)], rho=[fl(bg.rho[m]) for m in sorted(bg.rho)],
        terminal=dict(mu_tilde_upper=[fl(x) for x in mu_t], N_nu_c_upper=[fl(x) for x in tb["nu"]],
                      min_U_over_eps_jets=float(tb["min_V_lower"]), nsub=8, nbox=nbox_c),
        initial=dict(mu_tilde_upper=[fl(x) for x in mua_t], N_nu_a_upper=[fl(x) for x in ib["nu"]],
                     min_U_over_eps_jets=float(ib["min_V_lower"]), nbox=nbox_a),
        U=[fl(x) for x in U], Om_t=[fl(x) for x in Omt], Om_th=[fl(x) for x in Omth], K=[fl(x) for x in K],
        method_b=dict(C_upper=C, eps_times_C_at_evaluation_amplitude_upper=[float(up(e * iv.mpf(x))) for x in C],
                      C3_over_C0=C[3] / C[0], per_level_factor=[C[s + 1] / C[s] for s in range(SMAX)], rows=rows),
        wall_seconds=time.time() - t0)
    return out


def meta():
    return dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, argv=sys.argv[1:],
                python=sys.version.split()[0])


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "control":
        res = control()
    elif what == "cellD":
        # python -B h2c_constants.py cellD EPS_MAX LAM d1 d2 SPLIT0(0|1) N0 GOAL
        H2.N0 = int(sys.argv[7])
        res = halfturn(Fraction(sys.argv[2]), Fraction(sys.argv[3]), Fraction(sys.argv[8]),
                       d1=Fraction(sys.argv[4]), d2=Fraction(sys.argv[5]), split0=sys.argv[6] == "1")
    elif what == "halfturn":
        res = halfturn(Fraction(sys.argv[2]), Fraction(sys.argv[3]) if len(sys.argv) > 3 else LAM,
                       Fraction(sys.argv[4]) if len(sys.argv) > 4 else Fraction(9, 20))
    else:
        raise SystemExit(__doc__)
    res["meta"] = meta()
    print(json.dumps(res, indent=1))
