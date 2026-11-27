"""Route H2C library: interval jets, the two-harmonic B^m Wiener bootstrap, and sup bounds of th-derivatives.

Everything is outward-rounded mpmath.iv (40 digits, set by route 1's r1_common) on exact rational inputs.

Background (DERIVATION_H2C.md section 1): at t = a = 2,
    P = 1/5 + eps cos th + eta cos 2th,  Q = eps sin th + eta sin 2th,  P_t = -1/4,  Q_t = 0,  eta = lam eps,
with route 1's variables V = -t P_t, W = t P_th, X = -t e^P Q_t, Y = t e^P Q_th, frame (d_P, e^{-P} d_Q),
U_t = -(V, X)/t, U_th = (W, Y)/t, omega_t = -X/t, omega_th = Y/t. At lam = 0 every bound is route 1's (control C1).
"""
import math
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTE1 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route1_common_background"
sys.path.insert(0, os.path.join(HERE, "inputs"))
sys.path.insert(0, ROUTE1)

import mpmath  # noqa: E402

from r1_common import iv, ivq, up, down  # noqa: E402
from explicit_constants import w  # noqa: E402   route 1: w_m(j) = ((|j| + sqrt(j^2+4))/2)^m

A_Q = Fraction(2)
A_IV = ivq(A_Q)
E5 = iv.exp(ivq(Fraction(1, 5)))          # e^{P_h(a)}
EP0 = E5 * iv.sqrt(A_IV)                  # e^{p0} = e^{P_h(a)} a^{1/2}
ZERO = iv.mpf(0)


def hull(*xs):
    return iv.mpf([min(x.a for x in xs), max(x.b for x in xs)])


def sym(r):
    """[-r, r] for a nonnegative interval or number r (upper end used)."""
    rb = r.b if isinstance(r, mpmath.ctx_iv.ivmpf) else mpmath.mpf(r)
    return iv.mpf([-rb, rb])


# ------------------------------------------------------------------ Taylor jets with interval coefficients
class TJ:
    """Jet of a function on a theta-box: c[k] encloses f^(k)(th)/k! for every th in the box (and every admissible
    remainder). Pointwise identities (Leibniz, the power and exponential recurrences) evaluated in interval
    arithmetic give enclosures of the jets of products, powers and exponentials."""

    def __init__(self, c):
        self.c = list(c)

    @property
    def n(self):
        return len(self.c) - 1

    def __add__(self, o):
        if isinstance(o, TJ):
            return TJ([x + y for x, y in zip(self.c, o.c)])
        return TJ([self.c[0] + o] + self.c[1:])

    __radd__ = __add__

    def __sub__(self, o):
        if isinstance(o, TJ):
            return TJ([x - y for x, y in zip(self.c, o.c)])
        return TJ([self.c[0] - o] + self.c[1:])

    def __neg__(self):
        return TJ([-x for x in self.c])

    def __mul__(self, o):
        if isinstance(o, TJ):
            n = min(self.n, o.n)
            return TJ([sum((self.c[i] * o.c[k - i] for i in range(k + 1)), ZERO) for k in range(n + 1)])
        return TJ([x * o for x in self.c])

    __rmul__ = __mul__

    def deriv(self):
        return TJ([(k + 1) * self.c[k + 1] for k in range(self.n)])

    def pow(self, al):
        """g^al, g_0 > 0: h_k = (1/(k g_0)) sum_{i=1..k} (al i - (k - i)) g_i h_{k-i}."""
        g = self.c
        assert g[0].a > 0, "jet power of a function not bounded away from 0"
        h = [g[0] ** al]
        for k in range(1, self.n + 1):
            s = sum(((al * i - (k - i)) * g[i] * h[k - i] for i in range(1, k + 1)), ZERO)
            h.append(s / (k * g[0]))
        return TJ(h)

    def exp(self):
        """e^u: E_k = (1/k) sum_{i=1..k} i u_i E_{k-i}."""
        u = self.c
        E = [iv.exp(u[0])]
        for k in range(1, self.n + 1):
            E.append(sum((i * u[i] * E[k - i] for i in range(1, k + 1)), ZERO) / k)
        return TJ(E)

    def der(self, k):
        """Enclosure of the k-th derivative."""
        return math.factorial(k) * self.c[k]


def trig_jet(fn, k, X, n, phase=ZERO):
    """Jet of fn(k th + phase), fn in {'sin', 'cos'}, on the box X, order n."""
    out = []
    for j in range(n + 1):
        arg = k * X + phase + j * iv.pi / 2
        val = iv.sin(arg) if fn == "sin" else iv.cos(arg)
        out.append((iv.mpf(k) ** j) * val / math.factorial(j))
    return TJ(out)


def const_jet(x, n):
    return TJ([x] + [ZERO] * n)


def remainder_jet(r0, rder, n):
    """Jet of an unknown function with |f| <= r0 and |f^(j)| <= rder[j] (j >= 1)."""
    return TJ([sym(r0)] + [sym(rder[j]) / math.factorial(j) for j in range(1, n + 1)])


def unit_vector_bounds(V1, V2, n):
    """For V = (V1, V2) jets of order n (n <= 3): enclosures on the box of
       mu^(j) = d^j (1/|V|)  (j = 0..n)  and  |d^j nu|, nu = V/|V|  (j = 1..n),
    through nu = (cos psi, sin psi), psi' = (V1 V2' - V2 V1')/|V|^2, |nu'| = |psi'|,
    |nu''|^2 = psi''^2 + psi'^4, |nu'''|^2 = (psi''' - psi'^3)^2 + 9 psi'^2 psi''^2."""
    assert n <= 3
    g = V1 * V1 + V2 * V2
    mu = g.pow(iv.mpf(-1) / 2)
    cross = V1 * V2.deriv() - V2 * V1.deriv()          # order n - 1
    ginv = TJ(g.c[:n]).pow(iv.mpf(-1))                    # order n - 1
    psi1 = cross * ginv                                   # psi' jet, order n - 1
    p1 = psi1.der(0)
    out = {"g0": g.c[0], "mu": [abs(mu.der(j)) for j in range(n + 1)]}
    nus = []
    if n >= 1:
        nus.append(abs(p1))
    if n >= 2:
        p2 = psi1.der(1)
        nus.append(iv.sqrt(p2 ** 2 + p1 ** 4))
    if n >= 3:
        p3 = psi1.der(2)
        nus.append(iv.sqrt((p3 - p1 ** 3) ** 2 + 9 * p1 ** 2 * p2 ** 2))
    out["nu"] = nus
    return out


# ------------------------------------------------------------------ B^m Wiener bootstrap, two harmonics
def lin_sum(m, lam):
    """B^m norm factor of the linear modes: w_m(1) + 2 lam w_m(2) (mode-2 amplitude eta = lam eps, |p2'|, 2|p2| <= 2)."""
    return w(m, 1) + 2 * lam * w(m, 2)


def rstar_two(m, eps, lam, c):
    """rho_m <= eps^2 r*_m on [a, c]: B^m norm of the remainder of (V - 1/2, W, X, Y) summed over the four Riemann
    variables a+- = (V - 1/2) +- W, b+- = X +- Y (route 1 NOTES method item 4 with both harmonics in the linear part;
    at lam = 0 this is route 1's Background.rstar(m) for K = 1)."""
    S = lin_sum(m, lam)
    Ba = c * S
    Bb = EP0 * iv.sqrt(c) * S
    F0 = 2 * Bb ** 2 + 2 * Ba * Bb
    F1 = 2 * Bb + Ba
    F2 = iv.mpf(1) / 2
    r_a = 2 * A_IV * E5 * S * (iv.exp(eps * (w(m, 1) + lam * w(m, 2))) - 1) / eps
    lg = iv.log(c / A_IV)
    g = r_a + F0 * lg
    r_try = iv.mpf(up(g * iv.exp((1 + eps * F1) * lg)) * 1.001)
    kap = 1 + eps * F1 + F2 * eps ** 2 * r_try
    r_bound = g * iv.exp(kap * lg)
    assert r_bound.b < r_try.a, "B^m bootstrap does not close"
    return r_try


class Bg:
    """Background bounds on a delay cell [d1, d2] for every eps in (0, eps] (all bounds nondecreasing in eps)."""

    def __init__(self, eps_q, lam_q, d1, d2, smax=3, mode_cls=None):
        self.eps_q, self.lam_q = Fraction(eps_q), Fraction(lam_q)
        self.eps, self.lam = ivq(eps_q), ivq(lam_q)
        self.d1, self.d2 = d1, d2
        self.D = hull(ivq(d1) if not isinstance(d1, mpmath.ctx_iv.ivmpf) else d1,
                      ivq(d2) if not isinstance(d2, mpmath.ctx_iv.ivmpf) else d2)
        self.c = A_IV + self.D
        self.c1, self.c2 = iv.mpf(self.c.a), iv.mpf(self.c.b)
        self.smax = smax
        self.rs = {m: rstar_two(m, self.eps, self.lam, self.c2) for m in range(smax + 2)}
        self.rho = {m: self.eps ** 2 * self.rs[m] for m in self.rs}
        Mode = mode_cls
        jmax = int((float(self.D.b) + 0.5) // 0.25) + 1
        self.m1, self.m2 = Mode(1, 1, 0, jmax), Mode(2, 1, 0, jmax)
        self.p1, self.dp1 = self.m1.at(self.D)
        self.p2, self.dp2 = self.m2.at(self.D)
        self.PHc = ivq(Fraction(1, 5)) - iv.log(self.c / 2) / 2

    # sup over th of |d_th^j f| at t = c (linear part exact, remainder through B^j)
    def at_c(self, j):
        e, L, c2, D = self.eps, self.lam, self.c2, self.D
        r = self.rho[j] / 2
        k2 = iv.mpf(2) ** j
        vc = e * c2 * (abs(self.dp1) + L * k2 * abs(self.dp2)) + r         # d^j (V - 1/2)
        wc = e * c2 * (abs(self.p1) + 2 * L * k2 * abs(self.p2)) + r       # d^j W
        xc = e * EP0 * iv.sqrt(c2) * (abs(iv.sin(D)) + 2 * L * k2 * abs(iv.sin(2 * D))) + r   # d^j X
        yc = e * EP0 * iv.sqrt(c2) * (abs(iv.cos(D)) + 2 * L * k2 * abs(iv.cos(2 * D))) + r   # d^j Y
        U = iv.sqrt(((iv.mpf(1) / 2 if j == 0 else ZERO) + vc) ** 2 + xc ** 2) / self.c1
        return dict(vc=vc, wc=wc, xc=xc, yc=yc, U=iv.mpf(U.b), Om_t=iv.mpf((xc / self.c1).b),
                    Om_th=iv.mpf((yc / self.c1).b))

    # sup over [a, c2] x T of |d^j f| for the slab
    def slab_sup(self, j):
        e, L = self.eps, self.lam
        r = self.rho[j] / 2
        k2 = iv.mpf(2) ** j
        v = e * self.c2 * (1 + 2 * L * k2) + r            # d^j (V - 1/2), d^j W
        x = e * EP0 * iv.sqrt(self.c2) * (1 + 2 * L * k2) + r   # d^j X, d^j Y
        return v, x

    def K_j(self, j):
        """K^(j) = D1^(j) + d2 D0^(j): D1^(j) = 2 sup |d^j omega|, D0^(j) = sup ||d^j (M0 - M_h)|| (j >= 1)."""
        e, L = self.eps, self.lam
        k2 = iv.mpf(2) ** j
        m_om = e * E5 * (1 + 2 * L * k2) + self.rho[j] / (2 * A_IV)
        D1j = 2 * iv.sqrt(2) * m_om
        vv = [self.slab_sup(i)[0] for i in range(j + 1)]
        xx = [self.slab_sup(i)[1] for i in range(j + 1)]

        def lb(f, g):
            return sum((math.comb(j, i) * f[i] * g[j - i] for i in range(j + 1)), ZERO)
        E11 = 2 * lb(xx, xx) + 2 * lb(xx, xx)
        E12 = 2 * lb(vv, xx) + 2 * lb(vv, xx)
        E21 = xx[j]
        E22 = vv[j] + lb(vv, vv) + lb(vv, vv) + lb(xx, xx) + lb(xx, xx)
        D0j = iv.sqrt(E11 ** 2 + E12 ** 2 + E21 ** 2 + E22 ** 2) / A_IV ** 2
        Kj = D1j + ivq(self.d2) * D0j if not isinstance(self.d2, mpmath.ctx_iv.ivmpf) else D1j + self.d2 * D0j
        return dict(D1=iv.mpf(D1j.b), D0=iv.mpf(D0j.b), K=iv.mpf(Kj.b))


def terminal_bounds(bg, rho_val, nsub=8, nbox=1024, n=3):
    """Sup over th in [0, 2 pi), d in the cell and eps in (0, eps] of mu~^(j) = |d^j (1/|V|)| (j = 0..n) and |d^j nu_c|
    (j = 1..n), V = U_th(c)/eps = V0 + dV, |dV| <= rho_val (H2's sup-norm bound, componentwise), |d^j dV_i| <=
    rho_j / (2 c1 eps) (B^j bootstrap). Also min |V| from the jets (lower bound)."""
    e, L = bg.eps, bg.lam
    rder = {j: bg.rho[j] / (2 * bg.c1 * e) for j in range(1, n + 2)}
    mu = [ZERO] * (n + 1)
    nu = [ZERO] * n
    gmin = mpmath.inf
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
            R = remainder_jet(rho_val, rder, n)
            V1 = V1 + R
            V2 = V2 + R
            ub = unit_vector_bounds(V1, V2, n)
            gmin = min(gmin, ub["g0"].a)
            for j in range(n + 1):
                mu[j] = iv.mpf(max(mu[j].b, ub["mu"][j].b))
            for j in range(n):
                nu[j] = iv.mpf(max(nu[j].b, ub["nu"][j].b))
    return dict(mu_tilde=mu, nu=nu, min_V_lower=mpmath.sqrt(gmin))


def initial_bounds(eps_q, lam_q, nbox=2048, n=3):
    """Same at t = a, exactly: U_th(a)/eps = (-sin th - 2 lam sin 2th, e^{1/5} e^{eps h} (cos th + 2 lam cos 2th)),
    h = cos th + lam cos 2th, every eps in [0, eps_q]."""
    L = ivq(lam_q)
    E = iv.mpf([0, ivq(eps_q).b])
    mu = [ZERO] * (n + 1)
    nu = [ZERO] * n
    gmin = mpmath.inf
    TWO_PI = 2 * iv.pi
    for k in range(nbox):
        X = iv.mpf([(TWO_PI * k / nbox).a, (TWO_PI * (k + 1) / nbox).b])
        s1, s2 = trig_jet("sin", 1, X, n), trig_jet("sin", 2, X, n)
        c1, c2 = trig_jet("cos", 1, X, n), trig_jet("cos", 2, X, n)
        h = c1 + c2 * L
        g1 = c1 + c2 * (2 * L)
        V1 = -(s1 + s2 * (2 * L))
        V2 = ((h * E).exp() * g1) * E5
        ub = unit_vector_bounds(V1, V2, n)
        gmin = min(gmin, ub["g0"].a)
        for j in range(n + 1):
            mu[j] = iv.mpf(max(mu[j].b, ub["mu"][j].b))
        for j in range(n):
            nu[j] = iv.mpf(max(nu[j].b, ub["nu"][j].b))
    return dict(mu_tilde=mu, nu=nu, min_V_lower=mpmath.sqrt(gmin))
