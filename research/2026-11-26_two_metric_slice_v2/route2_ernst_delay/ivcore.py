"""Interval core for route 2 (own implementation; mpmath.iv, outward rounding throughout).

Background: + branch of the exact Ernst history at its node a,
    w = eps u(t) cos(k0 th),  t u'' + u' + k0^2 t u = 0,  u(a) = 0,  a u'(a) = 1,
    F(w) = cosh(sw) + (g/s) sinh(sw),  P_w = F'/F,  s = sqrt(g^2+q^2),
    P_t = -P_w w_t - 1/t,  P_th = -P_w w_th,  om_t = q w_th / F,  om_th = q w_t / F.
Frame tangent U_th = (P_th, om_th) = (alpha(w) sin x, beta(w) cos x), x = k0 th,
    alpha = eps k0 u P_w(w),  beta = q eps u' / F(w).

Seed: Taylor series in x = t - a with exact rational coefficients
    a(n+1)(n+2) c_{n+2} = -[(n+1)^2 c_{n+1} + k0^2 a c_n + k0^2 c_{n-1}],  c_0 = 0, c_1 = 1/a.
For n >= NT-1 the three weights sum to < 1, so |c_m| <= CMAX for every m (induction), and the
tails are bounded geometrically for 0 <= x <= XMAX < 1.
Monotone enclosures: on [a, a+XMAX] the code certifies u' > 0 and u'' < 0 on boxes, so on any
sub-interval u is increasing and u' decreasing and endpoint values enclose them.
"""
from fractions import Fraction

import mpmath

iv = mpmath.iv
iv.dps = 30

A_FR = Fraction(8, 5)
K0 = 4
NT = 60
XMAX = Fraction(9, 20)          # seed series used on [a, a + 0.45]

A = iv.mpf(A_FR.numerator) / A_FR.denominator
G = iv.mpf('0.55')
Q = iv.mpf('0.37')
SIG = iv.sqrt(G ** 2 + Q ** 2)
PM1 = iv.mpf([-1, 1])


def _coeffs():
    k2 = K0 ** 2
    c = [Fraction(0), 1 / A_FR]
    for n in range(NT - 1):
        prev = c[n - 1] if n >= 1 else Fraction(0)
        c.append(-((n + 1) ** 2 * c[n + 1] + k2 * A_FR * c[n] + k2 * prev) / (A_FR * (n + 1) * (n + 2)))
    n = NT - 1
    rho = Fraction(n + 1, 1) / (A_FR * (n + 2)) + Fraction(k2) / ((n + 1) * (n + 2)) + Fraction(k2) / (A_FR * (n + 1) * (n + 2))
    assert rho < 1
    # rho_n decreases in n for n >= NT-1 (each term does), so the bound holds for all later n.
    return c, max(abs(v) for v in c)


COEF_FR, CMAX_FR = _coeffs()
COEF = [iv.mpf(v.numerator) / v.denominator for v in COEF_FR]
CMAX = iv.mpf(CMAX_FR.numerator) / CMAX_FR.denominator
XM = iv.mpf(XMAX.numerator) / XMAX.denominator


def seed(x):
    """Enclosures of u, u', u'' at t = a + x for an interval x inside [0, XMAX]."""
    assert x.a >= 0 and x.b <= XM.a
    u = iv.mpf(0)
    for cf in reversed(COEF):
        u = u * x + cf
    up = iv.mpf(0)
    for n in range(NT, 0, -1):
        up = up * x + n * COEF[n]
    upp = iv.mpf(0)
    for n in range(NT, 1, -1):
        upp = upp * x + n * (n - 1) * COEF[n]
    xb = iv.mpf(x.b)
    one = iv.mpf(1)
    tail_u = CMAX * xb ** (NT + 1) / (one - xb)
    tail_up = CMAX * ((NT + 1) * xb ** NT - NT * xb ** (NT + 1)) / (one - xb) ** 2
    tail_upp = CMAX * xb ** (NT - 1) * (NT + 1) ** 2 * (one + xb) / (one - xb) ** 3
    return u + PM1 * tail_u, up + PM1 * tail_up, upp + PM1 * tail_upp


def certify_seed_monotone(xmax, nbox=400):
    """Certify u' > 0 and u'' < 0 on [a, a+xmax] by interval Taylor evaluation on boxes."""
    h = iv.mpf(xmax) / nbox
    min_up, max_upp = None, None
    for j in range(nbox):
        X = iv.mpf([(h * j).a, (h * (j + 1)).b])
        if X.a < 0:
            X = iv.mpf([0, X.b])
        _, up, upp = seed(X)
        min_up = up.a if min_up is None else min(min_up, up.a)
        max_upp = upp.b if max_upp is None else max(max_upp, upp.b)
    return {"u_prime_lower": float(min_up), "u_second_upper": float(max_upp),
            "monotone": bool(min_up > 0 and max_upp < 0)}


def seed_cell(x1, x2):
    """Enclosures of u, u' over t in [a+x1, a+x2] using certified monotonicity (u up, u' down)."""
    u1, up1, _ = seed(iv.mpf(x1))
    u2, up2, _ = seed(iv.mpf(x2))
    return iv.mpf([u1.a, u2.b]), iv.mpf([up2.a, up1.b])


def geod(w):
    """F, P_w for an interval w (exp form; mpmath.iv has no cosh/sinh)."""
    ex, emx = iv.exp(SIG * w), iv.exp(-SIG * w)
    F = ((1 + G / SIG) * ex + (1 - G / SIG) * emx) / 2
    Fw = ((SIG + G) * ex - (SIG - G) * emx) / 2
    return F, Fw / F


def fields(T, u, up, X, eps):
    """Background quantities on a box: t in T, x = k0 th in X, seed enclosures u, up."""
    cs, sn = iv.cos(X), iv.sin(X)
    w = eps * u * cs
    wt = eps * up * cs
    wth = -eps * K0 * u * sn
    F, Pw = geod(w)
    Pt = -Pw * wt - 1 / T
    Pth = -Pw * wth
    om_t = Q * wth / F
    om_th = Q * wt / F
    return dict(cs=cs, sn=sn, w=w, wt=wt, wth=wth, F=F, Pw=Pw, Pt=Pt, Pth=Pth, om_t=om_t, om_th=om_th)


def slab_box(T, u, up, X, eps):
    """Upper bounds on one (t, th) box: ||M0||, |omega|, ||Mtilde|| (= |E|+R), |F_tth|, |d_th F_tth|."""
    f = fields(T, u, up, X, eps)
    Pt, Pth, wt, wth = f["Pt"], f["Pth"], f["om_t"], f["om_th"]
    s = -(wt / T + Pt * wt - Pth * wth)
    m11 = 1 / (4 * T ** 2) - wt ** 2 + wth ** 2
    m22 = 1 / (4 * T ** 2) - Pt ** 2 + Pth ** 2
    m12 = Pt * wt - Pth * wth
    E = (m11 + m22) / 2
    R = iv.sqrt(((m11 - m22) / 2) ** 2 + m12 ** 2)
    E0 = E - (wt ** 2 - wth ** 2)
    M0 = iv.sqrt(E0 ** 2 + s ** 2) + R
    Mt = abs(E) + R
    om = iv.sqrt(wt ** 2 + wth ** 2)
    # curvature of the frame connection, F_tth = d_t om_th - d_th om_t, and its th-derivative
    eps_cs, eps_sn = eps * f["cs"], eps * f["sn"]
    wt_, wth_ = f["wt"], f["wth"]
    wtth = -eps_sn * K0 * up
    wthth = -eps_cs * K0 ** 2 * u
    Pw = f["Pw"]
    Pww = SIG ** 2 - Pw ** 2
    Gq = wt_ / T + Pw * (wt_ ** 2 - wth_ ** 2)
    Ftth = -Q * Gq / f["F"]
    Gq_th = wtth / T + Pww * wth_ * (wt_ ** 2 - wth_ ** 2) + 2 * Pw * (wt_ * wtth - wth_ * wthth)
    dFtth = -Q * (Gq_th - Gq * Pw * wth_) / f["F"]
    return dict(M0=M0.b, om=om.b, Mt=Mt.b, Ftth=abs(Ftth).b, dFtth=abs(dFtth).b, Flow=f["F"].a)


def tangent_pair_terms(uc, upc, X, Phi, eps):
    """Enclosures of N = U x U', D = U . U', |U|^2, |U'|^2 for U = U_th(c, x)/eps, U' = U_th(c, x+Phi)/eps."""
    Xp = X + Phi
    cs, csp = iv.cos(X), iv.cos(Xp)
    w, wp = eps * uc * cs, eps * uc * csp
    F, Pw = geod(w)
    Fp, Pwp = geod(wp)
    # U_th = eps * (k0 u P_w sin x, q u' cos x / F): the common factor eps cancels in the angle, so it is
    # left out here (an eps interval would otherwise decorrelate the two components).
    al, alp = K0 * uc * Pw, K0 * uc * Pwp
    be, bep = Q * upc / F, Q * upc / Fp
    p, r = al * bep, alp * be
    S2 = iv.sin(2 * X + Phi)
    C2 = iv.cos(2 * X + Phi)
    N = (p - r) / 2 * S2 - (p + r) / 2 * iv.sin(Phi)
    D = (al * alp + be * bep) / 2 * iv.cos(Phi) + (be * bep - al * alp) / 2 * C2
    c2X, c2Xp = iv.cos(2 * X), iv.cos(2 * Xp)
    U2 = (al ** 2 + be ** 2) / 2 + (be ** 2 - al ** 2) / 2 * c2X
    Up2 = (alp ** 2 + bep ** 2) / 2 + (bep ** 2 - alp ** 2) / 2 * c2Xp
    return N, D, U2, Up2


def lhs_sq_lower(N, D, U2, Up2, dphi=None):
    """Lower bound of (1-|cos|)/2 = sin^2/(2(1+|cos|)) for the angle between the two unit vectors,
    optionally rotated by the gauge increment dphi (interval)."""
    if dphi is not None:
        cph, sph = iv.cos(dphi), iv.sin(dphi)
        N, D = N * cph + D * sph, D * cph - N * sph
    P2 = U2 * Up2
    if P2.a <= 0:
        return None
    P = iv.sqrt(P2)
    s2 = N ** 2
    s2lo = s2.a if not (N.a <= 0 <= N.b) else mpmath.mpf(0)
    cabs = abs(D).b / P.a
    cabs = min(cabs, mpmath.mpf(1))
    den = iv.mpf(P2.b) * 2 * (1 + iv.mpf(cabs))
    return (iv.mpf(s2lo) / den).a


def lhs_sq_upper(N, D, U2, Up2, dphi=None):
    """Upper bound of the same quantity (used only to steer refinement)."""
    if dphi is not None:
        cph, sph = iv.cos(dphi), iv.sin(dphi)
        N, D = N * cph + D * sph, D * cph - N * sph
    P2 = U2 * Up2
    if P2.a <= 0:
        return mpmath.inf
    s2hi = max(abs(N.a), abs(N.b)) ** 2
    P = iv.sqrt(P2)
    cabs_lo = mpmath.mpf(0) if (D.a <= 0 <= D.b) else min(abs(D.a), abs(D.b)) / P.b
    den = iv.mpf(P2.a) * 2 * (1 + iv.mpf(min(cabs_lo, mpmath.mpf(1))))
    return (iv.mpf(s2hi) / den).b


def rhs_upper(d_hi, D0, D1):
    d = iv.mpf(d_hi)
    return (2 * (iv.exp(2 * d * (d * iv.mpf(D0) + iv.mpf(D1))) - 1)).b
