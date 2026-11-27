"""Route H2C: family-wide certificates on (0, eps_max] for C_s, the radii and the s = 3 composition.

DERIVATION_H2C.md section 11. The method-(b) recursion (h2c_constants.induction) is affine in u = 1/eps with
nonnegative coefficients. Every input is a bound valid uniformly on (0, eps_max], except the factor 1/eps in
1/|U_th(c)| = mu~/eps and 1/|U_th(a)| = mua~/eps:
  * H2's cell (kappa, G, rho, rho_a, min|U_th|/eps) holds for every eps in (0, eps_max] (H2 section 8);
  * the B^m bootstrap closes at eps_max with r_try, and g(eps), kappa(eps) are nondecreasing in eps, so the same r_try
    closes for every smaller eps;
  * the slab and c-values are sums of products of nonnegative terms that are nondecreasing in eps;
  * the jets of U_th(c)/eps use H2's uniform rho and the remainder-derivative bounds eps_max r*_j/(2 c1), which
    dominate eps r*_j/(2 c1) for eps <= eps_max; the jets of U_th(a)/eps take eps in [0, eps_max] as an interval.
Multiplying the recursion by eps therefore gives eps C_s(eps) = (recursion with mu~, mua~ and the u-free sources
qmax, 1/(2c), omega_t(c) multiplied by eps). One interval evaluation with eps in E = [0, eps_max] encloses
eps C_s(eps) for every eps in (0, eps_max] at once.

eps = 0 (continuous extension, proved): the rescaled tangent V(eps) = U_th(c)/eps satisfies |V(eps) - V0| <= rho(eps)
and |d^j (V(eps) - V0)| <= eps r*_j/(2 c1), both -> 0, so V extends continuously by V(0) := V0 in C^3 with
|V0| >= min|V0| > 0; U_th(a)/eps is explicit and continuous at eps = 0; kappa, G, U, omega, K are monotone bounds whose
eps = 0 values (rho = 0, RHS = 0, D1 = D0r = 0) satisfy the same inequalities. Hence every rescaled input, and the
rescaled recursion A + eps B, extends continuously to [0, eps_max] within the same enclosures, and E = [0, eps_max] is
the closed interval.

Radius: route 1's variation bound is var(r) = r Phi(r). Phi is enclosed over r in [0, r_max] by interval arithmetic, with
the bootstrap guess Dstar fixed at r_max (valid for every smaller r) and (e^x - 1)/x <= e^x. With U_s = sup eps C_s and
the eps-monotone background bounds at eps_max, every eps' in (0, eps_max] and r' = rhohat eps' satisfy
var(r'; eps') <= r' Phi <= eps'/(2 U_s) <= b(eps')/2 whenever rhohat <= min(r_max/eps_max, 1/(2 U_s Phi)). Hence
r_s(eps') >= rhohat eps' on the whole interval.

Usage: python -B h2c_family.py > out/family_wide.json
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
from h2c_lib import A_IV, EP0, ZERO, iv, ivq, up, down, w  # noqa: E402
import h2c_constants as HC  # noqa: E402
from h2c_radius import level_s  # noqa: E402
from explicit_constants import M_alg  # noqa: E402
from r1_common import delta_s  # noqa: E402
from h2_homog import Mode  # noqa: E402

V, vadd, vmul = HC.V, HC.vadd, HC.vmul
D1C, D2C, LAM = HC.D1C, HC.D2C, HC.LAM


def uniform_inputs(eps_q, lam=LAM, goal=Fraction(9, 20)):
    """Exactly halfturn()'s inputs, without the final division by eps (mu~, mua~ kept uniform)."""
    cellr = HC.h2_cell(eps_q, lam, goal)
    assert cellr["holds"]
    ki = cellr["kappa_info"]
    lhs = iv.mpf(math.nextafter(cellr["lhs_lower"], -math.inf))
    rhs = iv.mpf(math.nextafter(cellr["rhs_upper"], math.inf))
    B = iv.exp(iv.mpf(1) / 2)
    bg = LB.Bg(eps_q, lam, D1C, D2C, smax=HC.SMAX, mode_cls=Mode)
    U, Omt, Omth, K = HC.background_table(bg)
    rho_val = iv.mpf(math.nextafter(ki["rho_max"], math.inf))
    tb = LB.terminal_bounds(bg, rho_val, nsub=8, nbox=1024)
    ib = LB.initial_bounds(eps_q, lam, nbox=2048)
    mU = iv.mpf(math.nextafter(ki["min_U_over_eps_lower"], -math.inf))
    mUa = iv.mpf(math.nextafter(ki["min_Ua_over_eps_lower"], -math.inf))
    mu_t = list(tb["mu_tilde"])
    mu_t[0] = iv.mpf(min(mu_t[0].b, (1 / mU).b))
    mua_t = list(ib["mu_tilde"])
    mua_t[0] = iv.mpf(min(mua_t[0].b, (1 / mUa).b))
    P = dict(config="D", G=B + rhs, kappa=lhs - rhs, c1=bg.c1, c2=bg.c2, d2=ivq(D2C), qmax=iv.mpf(1),
             N=tb["nu"], mu_t=mu_t, U=U, Omt=Omt, Omth=Omth, K=K, Na=ib["nu"], mua_t=mua_t)
    return P, bg, cellr


def induction_scaled(P, E, smax=HC.SMAX):
    """eps-scaled copy of h2c_constants.induction: returns enclosures of eps C_s(eps) for every eps in E (interval),
    and of eps ||d^s f|| coefficients. mu~, mua~ replace mu, mua; the u-free sources are multiplied by E."""
    G, kap = P["G"], P["kappa"]
    sc = iv.sqrt(P["c2"] / A_IV)
    sa = iv.sqrt(A_IV / P["c1"])
    inv2c = 1 / (2 * P["c1"])
    N = [iv.mpf(1)] + list(P["N"])
    mu, U, Omt, Omth, K = P["mu_t"], P["U"], P["Omt"], P["Omth"], P["K"]
    qmax = P["qmax"]
    WU = [sum((math.comb(r, q) * Omth[q] * U[r - q] for q in range(r + 1)), ZERO) for r in range(smax + 1)]
    phi = [V(sum((math.comb(i, r) * (U[r] + WU[r]) for r in range(i + 1)), ZERO), inv2c, 0) for i in range(smax + 1)]
    b = [vadd(*[vmul(phi[i], math.comb(k, i) * mu[k - i]) for i in range(k + 1)]) for k in range(smax + 1)]
    g, F, Eh, out = [], [], [], []
    for s in range(smax + 1):
        if s == 0:
            Ec = vadd(V(E * (qmax + inv2c + Omt[0]), 0, 0), b[0])
        else:
            yr = vadd(*[vmul(g[s - j], math.comb(s, j) * N[j]) for j in range(1, s + 1)],
                      *[vmul(b[s - j], math.comb(s, j) * N[j]) for j in range(0, s + 1)],
                      V(E * (inv2c + sum((math.comb(s, j) * Omt[j] for j in range(s + 1)), ZERO)), 0, 0))
            Ec = vadd(V(E * qmax, 0, 0), yr)
        Fo = vadd(V(), *[vmul(Eh[s - j], P["d2"] * math.comb(s, j) * K[j]) for j in range(1, s + 1)])
        R = vmul(vadd(Ec, Fo), G)
        I = vadd(V(0, 0, sum((math.comb(s, j) * P["mua_t"][j] for j in range(s + 1)), ZERO) / (2 * A_IV)),
                 *[vmul(F[s - j], math.comb(s, j) * P["Na"][j - 1]) for j in range(1, s + 1)])
        I = vmul(I, sa)
        gs = vmul(vadd(R, I), 1 / kap)
        Fs = vmul(vadd(vmul(gs, G), R), sc)
        g.append(gs)
        F.append(Fs)
        Eh.append(vadd(vmul(gs, G), R))
        per_type = [iv.sqrt(sum((math.comb(s, i) * F[i][t] ** 2 for i in range(s + 1)), ZERO)) for t in range(3)]
        out.append(iv.mpf([max(x.a for x in per_type), max(x.b for x in per_type)]))
    return out


def unscaled_at(P, eps):
    """h2c_constants.induction at the point amplitude eps with the same uniform inputs (C_s(eps), not scaled)."""
    Q = dict(P, mu=[x / eps for x in P["mu_t"]], mua=[x / eps for x in P["mua_t"]])
    C, _ = HC.induction(Q)
    return C


def phi_per_r(bg, s, r_max):
    """Upper bound of var(r)/r for every r in (0, r_max] (route 1's nonlinear(), divided by r termwise)."""
    e, L = bg.eps, bg.lam
    a = A_IV
    Ms = M_alg(s)
    rho = bg.rho[s]
    S = LB.lin_sum(s, L)
    alpha = e * bg.c2 * S + rho
    beta = e * EP0 * iv.sqrt(bg.c2) * S + rho
    L1 = iv.sqrt(4 * beta ** 2 + 2 * alpha ** 2)
    L2 = iv.sqrt(6) * Ms
    lg = iv.mpf(iv.log(bg.c2 / a).b)
    r2 = iv.sqrt(2)
    Psi0 = r2 * a
    rm = ivq(r_max)
    D0max = r2 * a * rm
    Dstar = iv.mpf(up(2 * D0max * iv.exp((1 + L1) * lg)))
    Dhat = r2 * a * iv.exp((1 + L1 + Ms / r2 * Dstar) * lg)
    Dmax = Dhat * rm
    assert Dmax.b < Dstar.a, "state-difference bootstrap does not close on the r-interval"
    Psimax = Psi0 * iv.exp((1 + L1 + L2 * Dmax) * lg)
    Xhat = L2 * Dhat * Psimax * lg * iv.exp((1 + L1) * lg)
    dPmax = lg * Psimax / r2
    dPdiff_hat = lg * Xhat / r2
    DPmax = lg * Dmax / r2
    DPhat = lg * Dhat / r2
    EPhat = DPhat * iv.exp(Ms * DPmax)
    Lv = level_s(bg, s)
    xbar, vc, wc, xc, yc = Lv["xbar"], Lv["vc"], Lv["wc"], Lv["xc"], Lv["yc"]
    Ptil = e * (w(s, 1) + L * w(s, 2)) + lg * rho / 2
    m_emP = iv.exp(-iv.log(EP0)) * iv.sqrt(bg.c2) * iv.exp(Ptil)
    m_eP_c = EP0 / iv.sqrt(bg.c1) * iv.exp(Ptil)
    cinv = 1 / bg.c1
    O1 = lg * Xhat / r2 + Xhat * cinv
    mbg = iv.sqrt(wc ** 2 + vc ** 2 + yc ** 2 + xc ** 2)
    O3 = (2 * cinv) * (Xhat / (2 * r2) + Ms * Psimax * Dhat / 2 + mbg * Xhat / r2)
    DQ = lg * m_emP * (Ms * EPhat * (Psimax / r2 + (xbar + Ms * Dmax / r2) * dPmax) + Xhat / r2
                       + Ms * (Dhat / r2) * dPmax + xbar * dPdiff_hat)
    dDQ = cinv * (Ms * EPhat * (Psimax / r2 + (yc + Ms * Dmax / r2) * dPmax) + Xhat / r2
                  + Ms * (Dhat / r2) * dPmax + yc * dPdiff_hat)
    m_ePPth = m_eP_c * wc * cinv
    O2 = m_eP_c * DQ + r2 * (m_ePPth * DQ + dDQ)
    return O1 + O2 + O3


TC_CTAIL = {Fraction(1, 10000): 20.69, Fraction(3, 10000): 20.89}   # TC_REVIEW.md section 1 (sum of five field norms)


def bootstrap_margin(bg, s, r_max):
    """Dstar/Dmax at r_max in route 1's state-difference bootstrap (slack if well above 1)."""
    L = bg.lam
    Ms = M_alg(s)
    rho = bg.rho[s]
    S = LB.lin_sum(s, L)
    alpha = bg.eps * bg.c2 * S + rho
    beta = bg.eps * EP0 * iv.sqrt(bg.c2) * S + rho
    L1 = iv.sqrt(4 * beta ** 2 + 2 * alpha ** 2)
    lg = iv.mpf(iv.log(bg.c2 / A_IV).b)
    D0 = iv.sqrt(2) * A_IV * ivq(r_max)
    Dstar = iv.mpf(up(2 * D0 * iv.exp((1 + L1) * lg)))
    Dmax = D0 * iv.exp((1 + L1 + Ms / iv.sqrt(2) * Dstar) * lg)
    return float(down(Dstar / Dmax))


def family_radius(bg, s, U_s, eps_max):
    """Largest r_max (bisection to 0.1%) with r_max Phi(r_max) <= eps_max/(2 U_s); then rhohat = r_max/eps_max."""
    target = ivq(eps_max) / (2 * U_s)
    lo, hi, best = Fraction(0), None, None
    r = Fraction(1, 10 ** 12)
    for _ in range(200):
        try:
            Phi = phi_per_r(bg, s, r)
            ok = (ivq(r) * Phi).b < target.a
        except AssertionError:
            ok = False
        if ok:
            best = (r, Phi)
            lo = r
            r = r * 2 if hi is None else (lo + hi) / 2
        else:
            hi = r
            r = (lo + hi) / 2
        if hi is not None and lo > 0 and (hi - lo) / hi < Fraction(1, 1000):
            break
    r_max, Phi = best
    rhohat = r_max / Fraction(eps_max)
    assert (ivq(rhohat) * Phi).b <= (1 / (2 * U_s)).a
    return dict(r_max=str(r_max), r_max_float=float(r_max), Phi_upper=float(up(Phi)),
                rhohat=str(rhohat), rhohat_float=float(rhohat),
                statement=f"r_{s}(eps') >= {float(rhohat):.6e} eps' for every eps' in (0, {eps_max}]")


def main():
    t0 = time.time()
    out = dict(method=__doc__.split("\n\n")[0], rows=[])
    tail = json.load(open(os.path.join(HERE, "..", "h2_two_harmonic_cert", "out", "tail_lam0.03.json")))
    reftail = json.load(open(os.path.join(HERE, "..", "referee_wave_a", "tail_check", "tail_lam3e-2.json")))
    d3 = delta_s(3, Fraction(1, 2))
    for eps_q in (Fraction(1, 10000), Fraction(3, 10000)):
        P, bg, cellr = uniform_inputs(eps_q)
        e = ivq(eps_q)
        stored = json.load(open(os.path.join(HERE, "out", f"halfturn_e{'1e-4' if eps_q == Fraction(1, 10000) else '3e-4'}.json")))
        C_pt = unscaled_at(P, e)
        fam = induction_scaled(P, iv.mpf([0, e.b]))
        pt_scaled = induction_scaled(P, e)
        at_zero = induction_scaled(P, iv.mpf(0))
        U = [iv.mpf(x.b) for x in fam]
        ladder = []
        for k in range(0, 13):
            ek = e / 2 ** k
            Ck = unscaled_at(P, ek)
            ladder.append(dict(k=k, eps=float(ek.mid), eps_C=[float(up(ek * iv.mpf(c))) for c in Ck]))
            assert all(float(up(ek * iv.mpf(c))) <= float(U[s].b) * (1 + 1e-12) for s, c in enumerate(Ck))
        rad = {f"s{s}": family_radius(bg, s, U[s], eps_q) for s in (1, 3)}
        rng = [r for r in tail["ranges"] if r["eps0"] == str(eps_q)][0]
        rho3 = iv.mpf(rng["s=3"]["box_rho_upper"])
        rt = d3 * iv.sqrt(1 - rho3 ** 2) / ivq(2)
        kl = iv.pi / iv.sqrt(3) + iv.sqrt(2)
        # referee's independent tail box (control) and its linear-in-eps cover (Z_over_eps)
        rr = {r["spec"]: r for r in reftail["rows"]}
        ref_box = rr[f"0:{eps_q}"]["rho_upper"]
        ref_cov = rr[f"cover:{eps_q}:64"]
        zlin = iv.mpf(ref_cov["Z_over_eps_upper"])
        rt0 = d3 / ivq(2)                                    # eps -> 0: Z_bg(tau0) -> 0, margin 1
        # binding constraints at the two ends of (0, eps_max]
        bb = bootstrap_margin(bg, 3, Fraction(rad["s3"]["r_max"]))
        ends = {
            "eps -> 0 (continuous extension)": dict(
                nonlinear_radius="rhohat_3 eps -> 0: b(eps) >= eps/U_3 -> 0 (the configuration-D inverse degenerates)",
                tail_radius_lower=float(down(rt0)), tail_margin_1_minus_rho3=1.0,
                cell_inequality="ratio -> infinity (RHS -> 0)", binding="nonlinear radius (linear constant b = 1/C_3)"),
            f"eps = {eps_q}": dict(
                nonlinear_radius_lower=rad["s3"]["rhohat_float"] * float(eps_q),
                tail_radius_lower=float(down(rt)), tail_margin_1_minus_rho3=float(down(1 - rho3)),
                ratio_tail_to_nonlinear=float(down(rt)) / (rad["s3"]["rhohat_float"] * float(eps_q)),
                bootstrap_margin_Dstar_over_Dmax=bb, cell_inequality_ratio=cellr["ratio_lower"],
                binding="nonlinear radius: variation of the derivative reaches b/2 = 1/(2 C_3); the bootstrap and the "
                        "tail margin are slack")}
        row = dict(
            eps_interval=f"(0, {eps_q}]",
            control_point_C_equals_stored=[abs(a_ - b_) <= 1e-12 * b_ for a_, b_ in zip(C_pt, stored["method_b"]["C_upper"])],
            control_scaled_at_eps_max=[float(up(x)) for x in pt_scaled],
            eps_C_family_enclosure=[[float(down(x)), float(up(x))] for x in fam],
            U_s=[float(up(x)) for x in U],
            C_family_statement=[f"C_{s}(eps') <= {float(up(U[s])):.6e} / eps' for every eps' in (0, {eps_q}]"
                                for s in range(4)],
            ladder=ladder, radius=rad,
            composition=dict(
                K_family=f"K(eps') <= {float(up(2 * 2 * U[3])):.6e} / eps' + {float(up(kl)):.6f} for every eps' in (0, {eps_q}]",
                ball=f"H^3 ball of radius {rad['s3']['rhohat_float']:.6e} eps'",
                tail_radius_lower=float(down(rt)), rho3_upper=float(rho3.b),
                binding="nonlinear radius (rhohat eps_max << tail radius)",
                C_tail_TC=(TC_CTAIL[eps_q] if eps_q in TC_CTAIL else None),
                end_to_end=(f"C_tail K(eps') <= {TC_CTAIL[eps_q]} ({float(up(2 * 2 * U[3])):.6e}/eps' + {float(up(kl)):.6f})"
                            f" for every eps' in (0, {eps_q}] (sum of the five field norms; TC)")),
            ends=ends,
            referee_tail_control=dict(h2_box_rho3_upper=float(rho3.b), referee_box_rho3_upper=ref_box,
                                      rel_diff=abs(float(rho3.b) - ref_box) / ref_box,
                                      referee_Z_over_eps_upper=float(zlin.b),
                                      tail_radius_family=(f"tail radius >= delta_3 (1 - ({float(zlin.b):.6f} eps'/delta_3)^2)^(1/2)/a "
                                                          f"for eps' in (0, {eps_q}]")),
            eps_C_at_zero_upper=[float(up(x)) for x in at_zero],
            h2_cell_ratio=cellr["ratio_lower"])
        out["rows"].append(row)
        print(json.dumps(dict(eps=str(eps_q), U=row["U_s"], ctrl=row["control_point_C_equals_stored"],
                              rad={k: v["rhohat_float"] for k, v in rad.items()})), file=sys.stderr, flush=True)
    r1, r3 = out["rows"]
    out["C_family"] = ("CERTIFIED: for every eps' in (0, 1/10000]: eps' C_s(eps') <= " + str(r1["U_s"]) +
                       "; for every eps' in (0, 3/10000]: eps' C_s(eps') <= " + str(r3["U_s"]) + " (s = 0..3)")
    out["radius_family"] = ("CERTIFIED (assuming smoothness of the H^s flow): r_1(eps') >= " +
                            f"{r1['radius']['s1']['rhohat_float']:.6e} eps', r_3(eps') >= {r1['radius']['s3']['rhohat_float']:.6e} eps'"
                            " on (0, 1/10000]; r_1(eps') >= " +
                            f"{r3['radius']['s1']['rhohat_float']:.6e} eps', r_3(eps') >= {r3['radius']['s3']['rhohat_float']:.6e} eps'"
                            " on (0, 3/10000]")
    out["wall_seconds"] = time.time() - t0
    out["meta"] = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
