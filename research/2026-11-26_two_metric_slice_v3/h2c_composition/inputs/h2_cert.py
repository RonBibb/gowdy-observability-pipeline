"""Route H2: two-ended configuration-D inequality on the two-harmonic background (generalizes route 2, wave 4).

Background at t = a = 2 (DERIVATION_H2.md):
    P = 1/5 + eps cos th + eta cos 2th,  Q = eps sin th + eta sin 2th,  P_t = -1/4,  Q_t = 0,  eta = lam eps,
with lam >= 0 a fixed exact rational (or, with LAM = l1:l2, every lam in [l1, l2]). For every eps in (0, eps_max] and every
delay d in a cell [d1, d2]:
    (kappa_D - Delta') / (1 + zeta)  >  RHS = B (exp(B d2 (D1 + d2 D0r)) - 1),     B = e^{1/2}      (--split0)
    kappa_D - Delta_tot              >  RHS                                                          (default)
(route 2 DERIVATION_two_ended.md sections 5 and 7). Delta_S, Delta_C, zeta, B depend only on the homogeneous
reference (v* = 1/2) and are route 2's functions, copied. What is new:
  * the sup-norm characteristic bootstrap with both harmonics in the linear part,
        P = P_h + eps p1 cos th + eta p2 cos 2th + u,  Q = eps q1 sin th + eta q2 sin 2th + w,
        p_k'' + p_k'/t + k^2 p_k = 0, p_k(2) = 1, p_k'(2) = 0;  q_k = cos(k (t - 2));
  * D1, D0r per t-tile from the two-harmonic slab bounds;
  * the terminal tangent V = U_th(c)/eps = V0 + dV, |dV| <= rho, with
        V0(x) = (-p1(c) sin x - 2 lam p2(c) sin 2x,  e^{P_h(c)} (cos d cos x + 2 lam cos 2d cos 2x));
  * the initial tangent U_th(a)/eps = nu0 + dnu, |dnu| <= rho_a = e^{1/5} (e^{eps (1 + lam)} - 1)(1 + 2 lam),
        nu0(th) = (-sin th - 2 lam sin 2th,  e^{1/5} (cos th + 2 lam cos 2th));
  * kappa_D enclosed on theta-boxes over the full circle (no pi-periodicity with two harmonics), with the leading
    cross product V0(th + s d) x nu0(th) in product-to-sum form and route 2's perturbation lemma.
At lam = 0 every formula reduces to route 2's (positive control).

Usage:
  python -B h2_cert.py cell EPS_MAX LAM NSUB d1:d2 [d1:d2 ...] [--split0] [--goal=G] [--n0=N] > out.json
  python -B h2_cert.py grow EPS_MAX LAM START STOP W0 WMIN NSUB [--split0] [--goal=G] [--n0=N] > out.json
(all numbers exact rationals, e.g. 1/10000 3/100 7849/5000:7859/5000; LAM may be an interval l1:l2).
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

import h2_homog as CH  # noqa: E402  (copy of route 2 homog/cert_homog.py; route 1 path made absolute)
from h2_homog import Mode, delta_bound, iv, ivq, up  # noqa: E402

A = CH.A_FR
NT = 400
E5 = iv.exp(ivq(Fraction(1, 5)))


def lam_iv(lam):
    """lam: a Fraction (one ratio) or a pair (l1, l2) of Fractions (every ratio in [l1, l2]); returns an interval."""
    if isinstance(lam, tuple):
        return iv.mpf([ivq(lam[0]).a, ivq(lam[1]).b])
    return ivq(lam)


def lam_str(lam):
    return f"[{lam[0]}, {lam[1]}]" if isinstance(lam, tuple) else str(lam)


def parse_lam(spec):
    if ":" in spec:
        l1, l2 = (Fraction(x) for x in spec.split(":"))
        assert 0 <= l1 <= l2
        return (l1, l2)
    lam = Fraction(spec)
    assert lam >= 0
    return lam


def _mode_on(m, x1, x2):
    """(y, y') of mode m on the t-tile a + [x1, x2] (split at a Taylor grid point if the tile straddles one)."""
    X = iv.mpf([ivq(x1).a, ivq(x2).b])
    J1, J2 = int(x1 // CH.H), int(x2 // CH.H)
    if J1 == J2 or x2 == J2 * CH.H:
        return m.at(X)
    g = J2 * CH.H
    pa, dpa = m.at(iv.mpf([ivq(x1).a, ivq(g).b]))
    pb, dpb = m.at(iv.mpf([ivq(g).a, ivq(x2).b]))
    return (iv.mpf([min(pa.a, pb.a), max(pa.b, pb.b)]), iv.mpf([min(dpa.a, dpb.a), max(dpa.b, dpb.b)]))


def tiles_on(c2, lam):
    """t-tiles [2 + j h, 2 + (j+1) h] covering [2, c2], h = (c2 - 2)/NT, with both harmonics' linear modes."""
    d2 = c2 - A
    h = d2 / NT
    jmax = int((d2 + 2 * CH.H) // CH.H) + 1
    m1 = Mode(1, 1, 0, jmax)                       # p1, p1'
    m2 = Mode(2, 1, 0, jmax)                       # p2, p2'
    L = lam_iv(lam)
    out = []
    for j in range(NT):
        x1, x2 = j * h, (j + 1) * h
        X = iv.mpf([ivq(x1).a, ivq(x2).b])
        p, dp = _mode_on(m1, x1, x2)
        p2, dp2 = _mode_on(m2, x1, x2)
        T = ivq(A) + X
        q, dq = iv.cos(X), -iv.sin(X)
        q2, dq2 = iv.cos(2 * X), -2 * iv.sin(2 * X)
        PH = ivq(Fraction(1, 5)) - iv.log(T / 2) / 2
        # sup over theta of the linear parts, divided by eps (DERIVATION_H2.md section 2)
        mPt = abs(dp) + L * abs(dp2)               # |L_t| / eps,   L_t = eps p1' cos th + eta p2' cos 2th
        mPth = abs(p) + 2 * L * abs(p2)            # |L_th| / eps,  L_th = -eps p1 sin th - 2 eta p2 sin 2th
        mQt = abs(dq) + L * abs(dq2)               # |M_t| / eps,   M_t = eps q1' sin th + eta q2' sin 2th
        mQth = abs(q) + 2 * L * abs(q2)            # |M_th| / eps,  M_th = eps q1 cos th + 2 eta q2 cos 2th
        mPw = iv.mpf(max(mPt.b, mPth.b))           # max(|L_t|, |L_th|) / eps
        mQu = iv.mpf(max(mQt.b, mQth.b))           # max(|M_t|, |M_th|) / eps
        # Euclidean |(M_t, M_th)| / eps <= max(|q1'|, |q1|) + lam max(|q2'|, 2|q2|)
        mQe = iv.mpf(max(abs(q).b, abs(dq).b)) + L * iv.mpf(max(abs(dq2).b, (2 * abs(q2)).b))
        # leading N_w / eps^2 = c1 sin th + c2 sin 2th + c3 sin 3th + c4 sin 4th
        c1 = L * (-dp * dq2 + dp2 * dq + 2 * p * q2 - 2 * p2 * q)
        c2 = -(dp * dq + p * q)
        c3 = -L * (dp * dq2 + dp2 * dq + 2 * p * q2 + 2 * p2 * q)
        c4 = -L ** 2 * (dp2 * dq2 + 4 * p2 * q2)
        cN = abs(c1) + abs(c2) + abs(c3) + abs(c4)
        Pamp = abs(p) + L * abs(p2)                # |P - P_h - u| / eps
        out.append(dict(X=X, T=T, p=p, dp=dp, p2=p2, dp2=dp2, q=q, dq=dq, q2=q2, dq2=dq2, PH=PH, w=ivq(h),
                        mPt=mPt, mPth=mPth, mQt=mQt, mQth=mQth, mPw=mPw, mQu=mQu, mQe=mQe, cN=cN, Pamp=Pamp))
    return out


def bootstrap(tiles, em):
    """sup_th(|u_t| + |u_th|) <= eps^2 Mu(t), sup_th(|w_t| + |w_th|) <= eps^2 Mw(t) for every eps in (0, em]."""
    def integrals(Bu, Bw):
        gu, gw = [], []
        for t in tiles:
            Pmax = t["PH"] + em * t["Pamp"] + Bu * em ** 2 * t["X"]
            gu.append(iv.mpf((iv.exp(2 * Pmax) * (t["mQu"] + Bw * em) ** 2).b) * t["w"])
            gw.append(iv.mpf((t["cN"] + 2 * em * (t["mPw"] * Bw + t["mQu"] * Bu) + 2 * Bu * Bw * em ** 2).b) * t["w"])
        return gu, gw
    gu0, gw0 = integrals(iv.mpf(0), iv.mpf(0))
    Bu = iv.mpf(up(sum(gu0, iv.mpf(0)) * iv.mpf("1.02") + iv.mpf("0.01")))
    Bw = iv.mpf(up(sum(gw0, iv.mpf(0)) * iv.mpf("1.02") + iv.mpf("0.01")))
    gu, gw = integrals(Bu, Bw)
    Iu, Iw = sum(gu, iv.mpf(0)), sum(gw, iv.mpf(0))
    assert Iu.b < Bu.a and Iw.b < Bw.a, "bootstrap does not close"
    Mu, Mw, su, sw = [], [], iv.mpf(0), iv.mpf(0)
    for a_, b_ in zip(gu, gw):
        su, sw = su + a_, sw + b_
        Mu.append(iv.mpf(su.b))
        Mw.append(iv.mpf(sw.b))
    return dict(B_u=Bu, B_w=Bw, I_u=Iu, I_w=Iw, Mu=Mu, Mw=Mw)


def slab_D_exact(tiles, bs, em):
    """D1 = 2 sup |omega| and D0r = sup ||M0 - diag(1/4, 0)/t^2|| (exact 2x2 norm) on [2, c2]."""
    D1, D0r = iv.mpf(0), iv.mpf(0)
    pm = iv.mpf([-1, 1])
    for j, t in enumerate(tiles):
        Mu, Mw = bs["Mu"][j], bs["Mw"][j]
        T = t["T"]
        Pmax = t["PH"] + em * t["Pamp"] + bs["B_u"] * em ** 2 * t["X"]
        eP = iv.exp(iv.mpf(Pmax.b))
        om = eP * (em * t["mQe"] + em ** 2 * Mw)
        D1 = iv.mpf(max(D1.b, (2 * om).b))
        dV = pm * (T * (em * t["mPt"] + em ** 2 * Mu)).b
        W = pm * (T * (em * t["mPth"] + em ** 2 * Mu)).b
        X = pm * (T * eP * (em * t["mQt"] + em ** 2 * Mw)).b
        Y = pm * (T * eP * (em * t["mQth"] + em ** 2 * Mw)).b
        V = iv.mpf(1) / 2 + dV
        sigma = X * (1 - V) + W * Y
        S11 = -2 * X ** 2 + 2 * Y ** 2
        S22 = -(X ** 2 - Y ** 2) - (dV + dV ** 2) + W ** 2
        S12 = V * X - W * Y
        E, F = (S11 + S22) / 2, (S11 - S22) / 2
        nrm = iv.sqrt(E ** 2 + sigma ** 2) + iv.sqrt(F ** 2 + S12 ** 2)
        D0r = iv.mpf(max(D0r.b, (nrm / T ** 2).b))
    return D1, D0r


def delta_C_bound(d1, d2, B):
    """Copy of route 2 cert_two_ended.delta_C_bound (homogeneous reference only; independent of eps and lam)."""
    dm = (d1 + d2) / 2
    hcell = d2 - d1
    c1, cm = A + d1, A + dm
    jmax = int((d2 + 2 * CH.H) // CH.H) + 1
    mu = ivq(CH.MU)
    a_iv = ivq(A)
    D1i, D2i = ivq(d1), ivq(d2)
    mv = ivq(hcell) / 2 * mu * D2i * B / (a_iv * ivq(c1))
    terms = {}
    Dc = iv.mpf([D1i.a, D2i.b])
    Cc = a_iv + Dc
    e0 = iv.sqrt(Cc / a_iv) * (1 - iv.log(Cc / a_iv) / 2) - 1
    terms[0] = abs(e0).b
    y_a = 1 / iv.sqrt(a_iv)
    yp_a = -1 / (2 * a_iv * iv.sqrt(a_iv))
    for k in range(1, CH.KMAX + 1):
        m0, m1 = Mode(k, 1, 0, jmax), Mode(k, 0, 1, jmax)
        y0c, _ = m0.at(dm)
        y1c, _ = m1.at(dm)
        z1 = iv.sqrt(ivq(cm)) * (y_a * y0c + yp_a * y1c)
        terms[k] = (abs(z1 - iv.cos(k * ivq(dm))) + mv).b
    tail = (B * mu * D2i / (a_iv * ivq(c1) * (CH.KMAX + 1))).b
    kstar = max(terms, key=lambda k: terms[k])
    nz = max(max(v for k, v in terms.items() if k >= 1), tail)
    S10 = iv.sqrt(a_iv * Cc) * iv.log(Cc / a_iv)
    zeta = (abs(e0) * Dc / S10).b
    return max(max(terms.values()), tail), {"k_at_max": kstar, "tail_upper": float(tail), "nonzero_k_max": float(nz),
                                             "e0_upper": float(terms[0]), "zeta_upper": float(zeta),
                                             "per_k_upper": {str(k): float(v) for k, v in list(terms.items())[:8]}}


def leading_terminal(D, m1, m2):
    """Leading terminal-tangent coefficients on a delay interval D: A1 = p1(c), A2 = p2(c), Bc, B2, PHc."""
    A1, _ = m1.at(D)
    A2, _ = m2.at(D)
    C = ivq(A) + D
    PHc = ivq(Fraction(1, 5)) - iv.log(C / 2) / 2
    Bc = iv.exp(PHc) * iv.cos(D)
    B2 = iv.exp(PHc) * iv.cos(2 * D)
    return A1, A2, Bc, B2, PHc


def rho_terminal(D, A1, A2, PHc, bs, em, L):
    """|U_th(c)/eps - V0| <= rho for every eps in (0, em] and d in D (DERIVATION_H2.md section 3)."""
    Mu_c, Mw_c = bs["Mu"][-1], bs["Mw"][-1]
    U = em ** 2 * Mu_c * D
    x = em * abs(A1) + em * L * abs(A2) + U
    al = em * Mu_c
    be = iv.exp(PHc) * ((iv.exp(x) - 1) * (abs(iv.cos(D)) + 2 * L * abs(iv.cos(2 * D))) + iv.exp(x) * em * Mw_c)
    return iv.mpf(iv.sqrt(al ** 2 + be ** 2).b)


def V0_comp(x, A1, A2, Bc, B2, L):
    return -A1 * iv.sin(x) - 2 * L * A2 * iv.sin(2 * x), Bc * iv.cos(x) + 2 * L * B2 * iv.cos(2 * x)


def nu0_comp(X, L):
    return -iv.sin(X) - 2 * L * iv.sin(2 * X), E5 * (iv.cos(X) + 2 * L * iv.cos(2 * X))


def cross_ps(X, s, D, A1, A2, Bc, B2, L):
    """V0(X + s D) x nu0(X) in product-to-sum form (DERIVATION_H2.md section 4)."""
    sD = s * D
    Pm, Pp = (Bc - A1 * E5) / 2, (Bc + A1 * E5) / 2
    Qm, Qp = B2 - A2 * E5, B2 + A2 * E5
    return (Pm * iv.sin(2 * X + sD) - Pp * iv.sin(sD)
            + L * ((Bc - A1 * E5) * iv.sin(3 * X + sD) - (Bc + A1 * E5) * iv.sin(sD - X))
            + L * (Qm * iv.sin(3 * X + 2 * sD) - Qp * iv.sin(X + 2 * sD))
            + 2 * L ** 2 * (Qm * iv.sin(4 * X + 2 * sD) - Qp * iv.sin(2 * sD)))


def kappa_two_ended(dlo, dhi, bs, em, L, target, goal, nsub=8, n0=512, min_w=2.0 ** -20, w_acc=2.0 ** -12,
                    max_eval=600000):
    """Certified lower bound of kappa_D over every d in [dlo, dhi] and eps in (0, em]; None and a failure record if
    some theta-box cannot clear `target`. Boxes are refined until they clear `goal` (>= target) or are narrower
    than w_acc (then they must clear `target`)."""
    jmax = int((dhi + 2 * CH.H) // CH.H) + 1
    m1, m2 = Mode(1, 1, 0, jmax), Mode(2, 1, 0, jmax)
    TWO_PI = 2 * iv.pi
    rho_a = E5 * (iv.exp(em * (1 + L)) - 1) * (1 + 2 * L)
    worst, evals, minV0, minnu = mpmath.inf, 0, mpmath.inf, mpmath.inf
    rho_max, worst_at, worst_sub = iv.mpf(0), None, None
    subs = []
    for s_i in range(nsub):
        a1 = dlo + (dhi - dlo) * Fraction(s_i, nsub)
        a2 = dlo + (dhi - dlo) * Fraction(s_i + 1, nsub)
        D = iv.mpf([ivq(a1).a, ivq(a2).b])
        A1, A2, Bc, B2, PHc = leading_terminal(D, m1, m2)
        rho = rho_terminal(D, A1, A2, PHc, bs, em, L)
        rho_max = iv.mpf(max(rho_max.b, rho.b))
        sub_worst, sub_minV0 = mpmath.inf, mpmath.inf
        boxes = [iv.mpf([(TWO_PI * k / n0).a, (TWO_PI * (k + 1) / n0).b]) for k in range(n0)]
        while boxes:
            new = []
            for X in boxes:
                evals += 1
                n1, n2 = nu0_comp(X, L)
                nu2 = n1 ** 2 + n2 ** 2
                ok, lo2 = True, mpmath.mpf(0)
                box_V0, box_nu = mpmath.inf, mpmath.inf
                if nu2.a <= 0:
                    ok = False
                else:
                    nun = iv.sqrt(nu2)
                    box_nu = nun.a
                    eta_a = rho_a / nun.a
                    for sign in (1, -1):
                        v1, v2 = V0_comp(X + sign * D, A1, A2, Bc, B2, L)
                        V2 = v1 ** 2 + v2 ** 2
                        if V2.a <= 0:
                            ok = False
                            break
                        Vn = iv.sqrt(V2)
                        box_V0 = min(box_V0, Vn.a)
                        cr = cross_ps(X, sign, D, A1, A2, Bc, B2, L)
                        a0 = (abs(cr) / (Vn * nun)).a
                        s_eta = (rho / Vn.a + eta_a).b
                        if s_eta >= 1:
                            ok = False
                            break
                        c_eta = iv.sqrt(1 - iv.mpf(s_eta) ** 2).a
                        a0i = iv.mpf(min(a0, mpmath.mpf(1)))
                        alow = a0i * c_eta - iv.sqrt(1 - a0i ** 2) * s_eta
                        if alow.a > 0:
                            lo2 += (alow ** 2).a
                kap = mpmath.sqrt(lo2 / 2) if ok else mpmath.mpf(0)
                width = X.b - X.a
                if ok and (kap > goal or (kap > target and width < w_acc)):
                    # summary minima over the accepted cover only (boxes bisected later do not count)
                    minV0, sub_minV0, minnu = min(minV0, box_V0), min(sub_minV0, box_V0), min(minnu, box_nu)
                    if kap < worst:
                        worst, worst_at, worst_sub = kap, [float(X.a), float(X.b)], [str(a1), str(a2)]
                    sub_worst = min(sub_worst, kap)
                elif width < min_w or evals > max_eval:
                    return None, dict(evaluations=evals, fail_sub=[str(a1), str(a2)], fail_box=[float(X.a), float(X.b)],
                                      kappa_lower=float(kap), target=float(target), rho=float(rho.b),
                                      rho_a=float(rho_a.b), box_ok=ok)
                else:
                    mid = X.mid
                    new += [iv.mpf([X.a, mid]), iv.mpf([mid, X.b])]
            boxes = new
        subs.append(dict(sub=[str(a1), str(a2)], kappa_lower=float(sub_worst), min_V0_lower=float(sub_minV0),
                         rho=float(rho.b), min_U_over_eps_lower=float((iv.mpf(sub_minV0) - rho).a),
                         A1=[float(A1.a), float(A1.b)], A2=[float(A2.a), float(A2.b)]))
    # min_V0_lower, min_nu0_lower: minima over the accepted theta-boxes (the final cover). min_U_over_eps_lower: min over
    # sub-cells of (min |V0| - rho), a lower bound of min |U_th(c)|/eps; min_V0_minus_rho_max mixes sub-cells.
    return worst, dict(evaluations=evals, min_V0_lower=float(minV0), min_nu0_lower=float(minnu), rho_max=float(rho_max.b),
                       rho_a=float(rho_a.b), min_U_over_eps_lower=min(s_["min_U_over_eps_lower"] for s_ in subs),
                       min_V0_minus_rho_max=float((iv.mpf(minV0) - rho_max).a),
                       min_Ua_over_eps_lower=float((iv.mpf(minnu) - rho_a).a), worst_box=worst_at, worst_sub=worst_sub,
                       subcells=subs)


N0 = 512


def cell(d1, d2, nsub, em_q, lam_q, split0, goal_q=None):
    t0 = time.time()
    em, L = ivq(em_q), lam_iv(lam_q)
    tiles = tiles_on(A + d2, lam_q)
    bs = bootstrap(tiles, em)
    D1, D0r = slab_D_exact(tiles, bs, em)
    B = iv.exp(iv.mpf(max(1.0, float(up(ivq(CH.MU) * (ivq(d2) / ivq(A)) ** 2)))) / 2)
    dS, dSi = delta_bound(d1, d2, B)
    dC, dCi = delta_C_bound(d1, d2, B)
    D2i = ivq(d2)
    rhs = B * (iv.exp(B * D2i * (D1 + D2i * D0r)) - 1)
    if split0:
        Dtot = iv.sqrt(iv.mpf(dS) ** 2 + iv.mpf(dCi["nonzero_k_max"]) ** 2)
        zeta = iv.mpf(dCi["zeta_upper"])
    else:
        Dtot = iv.sqrt(iv.mpf(dS) ** 2 + iv.mpf(dC) ** 2)
        zeta = iv.mpf(0)
    target = (Dtot + (1 + zeta) * rhs).b
    goal = max(target, mpmath.mpf(goal_q.numerator) / goal_q.denominator) if goal_q is not None else target
    kap, info = kappa_two_ended(d1, d2, bs, em, L, target, goal, nsub=nsub, n0=N0)
    out = dict(cell=[str(d1), str(d2)], d=[float(d1), float(d2)], eps_max=str(em_q), lam=lam_str(lam_q),
               eps_set=f"(0, {em_q}]", eta_set=f"eta = lam eps, lam in {lam_str(lam_q)}",
               bootstrap=dict(B_u=float(bs["B_u"].b), B_w=float(bs["B_w"].b), I_u=float(bs["I_u"].b),
                              I_w=float(bs["I_w"].b), Mu_c=float(bs["Mu"][-1].b), Mw_c=float(bs["Mw"][-1].b)),
               D1_upper=float(D1.b), D0r_upper=float(D0r.b), B=float(B.b),
               Delta_S=float(dS), Delta_S_k=dSi["k_at_max"], Delta_C=float(dC), Delta_C_k=dCi["k_at_max"],
               Delta_C_nonzero_k=dCi["nonzero_k_max"], Delta_tot=float(Dtot.b), split0=split0, zeta_upper=float(zeta.b),
               rhs_upper=float(rhs.b), target=float(target), goal=float(goal), kappa_info=info)
    if kap is not None:
        lhs = (iv.mpf(kap) - Dtot) / (1 + zeta)
        out.update(kappa_D_lower=float(kap), lhs_lower=float(lhs.a), ratio_lower=float((lhs / rhs).a),
                   holds=bool(lhs.a > rhs.b))
    else:
        out.update(holds=False)
    out["wall_seconds"] = time.time() - t0
    return out


def grow(start, stop, w0, wmin, nsub, em_q, lam_q, split0, goal_q):
    up_dir = stop > start
    d, w, cells, t0, last_fail = start, w0, [], time.time(), None
    while True:
        lo_, hi_ = (d, min(d + w, stop)) if up_dir else (max(d - w, stop), d)
        try:
            r = cell(lo_, hi_, nsub, em_q, lam_q, split0, goal_q)
            ok = r["holds"]
        except AssertionError as exc:
            r, ok = {"cell": [str(lo_), str(hi_)], "error": str(exc)}, False
        print(json.dumps(dict(cell=[str(lo_), str(hi_)], holds=ok, ratio=r.get("ratio_lower"),
                              sec=round(r.get("wall_seconds", 0), 1))), file=sys.stderr, flush=True)
        if ok:
            keep = ("cell", "d", "ratio_lower", "kappa_D_lower", "lhs_lower", "rhs_upper", "Delta_S", "Delta_C",
                    "Delta_tot", "zeta_upper", "D0r_upper", "D1_upper", "wall_seconds")
            cells.append({k: r[k] for k in keep} | {"min_U_over_eps_lower": r["kappa_info"]["min_U_over_eps_lower"],
                                                     "rho_max": r["kappa_info"]["rho_max"]})
            d = hi_ if up_dir else lo_
            if d == stop:
                break
            w = min(2 * w, w0)
        else:
            last_fail = {k: v for k, v in r.items() if k in ("cell", "kappa_info", "Delta_tot", "rhs_upper", "target",
                                                               "error")}
            w = w / 2
            if w < wmin:
                break
    span = [min(Fraction(c["cell"][0]) for c in cells), max(Fraction(c["cell"][1]) for c in cells)] if cells else None
    return dict(grow=dict(start=str(start), stop=str(stop), w0=str(w0), wmin=str(wmin), nsub=nsub),
                certified_interval=[str(span[0]), str(span[1]), float(span[0]), float(span[1])] if span else None,
                reached_stop=(d == stop), last_failure=last_fail, cells=cells, wall_seconds=time.time() - t0)


def _meta(em_q, lam_q, extra):
    m = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, eps_set=f"(0, {em_q}]",
             lam=lam_str(lam_q), NT=NT, method="two-ended pointwise free bound kappa_D (route 2 DERIVATION_two_ended.md), "
             "homogeneous reference, two-harmonic sup-norm bootstrap (DERIVATION_H2.md)", argv=sys.argv[1:])
    m.update(extra)
    return m


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    split0 = "--split0" in sys.argv
    goal_q = None
    for a in sys.argv[1:]:
        if a.startswith("--goal="):
            goal_q = Fraction(a.split("=", 1)[1])
        if a.startswith("--n0="):
            N0 = int(a.split("=", 1)[1])
    what = args[0]
    em_q, lam_q = Fraction(args[1]), parse_lam(args[2])
    if what == "cell":
        nsub = int(args[3])
        cells = []
        for spec in args[4:]:
            lo, hi = (Fraction(x) for x in spec.split(":"))
            r = cell(lo, hi, nsub, em_q, lam_q, split0, goal_q)
            print(json.dumps(dict(cell=r["cell"], holds=r["holds"], ratio=r.get("ratio_lower"),
                                  kappa=r.get("kappa_D_lower"), sec=round(r["wall_seconds"], 1))), file=sys.stderr, flush=True)
            cells.append(r)
        print(json.dumps(dict(meta=_meta(em_q, lam_q, dict(nsub=nsub, split0=split0, n0=N0, goal=str(goal_q))),
                              cells=cells), indent=1))
    elif what == "grow":
        start, stop, w0, wmin = (Fraction(x) for x in args[3:7])
        nsub = int(args[7])
        print(json.dumps(dict(meta=_meta(em_q, lam_q, dict(nsub=nsub, split0=split0, n0=N0, goal=str(goal_q))),
                              **grow(start, stop, w0, wmin, nsub, em_q, lam_q, split0, goal_q)), indent=1))
    else:
        raise SystemExit(__doc__)
