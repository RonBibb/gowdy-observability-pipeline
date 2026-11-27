"""Exact rank-two Gowdy-to-Ernst background at its common initial node.

Independent implementation from the TeX (exact_inhomogeneous.tex eq. (invisible),
rank_two.tex eq. (ernst)).  Seed phase w = eps*u(t)*cos(k0*theta) with u(a)=0,
a*u'(a)=1; seed geodesic with frame tangent (g, q) at (P0, Q0); current
C = q*exp(P0).  Transformed (tilde) fields, written here without tildes:

    P  = -P0 - log F(w) - log t,      F(w) = cosh(s w) + (g/s) sinh(s w)
    Q  = C*eps*t*u'(t)*sin(k0 th)/k0
    Pt = -P_w w_t - 1/t,  Pth = -P_w w_th,  P_w = (s sinh(s w)+g cosh(s w))/F
    Qt = C t w_th,        Qth = C t w_t

The branch is the sign of g.  Three precisions: float64 (scipy Bessel),
longdouble (mpmath Bessel at dps 40 rounded to binary128), mpmath.
"""
from dataclasses import dataclass, replace
import math

import mpmath as mp
import numpy as np
from scipy.special import j0, j1, y0, y1

GOLDEN_FRACTION = (math.sqrt(5.0) - 1.0) / 2.0


def golden_delay(partial_quotient):
    """d with d/pi = [0; m, 1, 1, 1, ...] = 1/(m + (sqrt5-1)/2)."""
    return math.pi / (partial_quotient + GOLDEN_FRACTION)


def golden_delay_mp(partial_quotient):
    return mp.pi / (partial_quotient + (mp.sqrt(5) - 1) / 2)


def convergent_denominators(partial_quotient, limit):
    """Denominators q_n of the continued fraction [0; m, 1, 1, ...] up to limit."""
    quotients = [partial_quotient] + [1] * 200
    q_m2, q_m1 = 0, 1  # q_{-1} = 0, q_0 = 1 for x = [0; a_1, a_2, ...]
    out = []
    for a_n in quotients:
        q_n = a_n * q_m1 + q_m2
        q_m2, q_m1 = q_m1, q_n
        if q_n > limit:
            break
        if q_n > 0:
            out.append(q_n)
    return out


@dataclass(frozen=True)
class Ernst:
    a: float = 1.6
    k0: int = 4
    eps: float = 0.12
    P0: float = 0.2
    g: float = 0.55
    q: float = 0.37

    @property
    def sigma(self):
        return math.hypot(self.g, self.q)

    @property
    def C(self):
        return self.q * math.exp(self.P0)

    def other_branch(self):
        return replace(self, g=-self.g)

    # ---------------- seed phase u(t) ----------------
    def seed_phase(self, t):
        k = self.k0
        A, B = j0(k * self.a), y0(k * self.a)
        u = math.pi / 2 * (A * y0(k * t) - B * j0(k * t))
        ut = math.pi * k / 2 * (-A * y1(k * t) + B * j1(k * t))
        return u, ut

    def seed_phase_mp(self, t):
        k = self.k0
        a = mp.mpf(self.a)
        t = mp.mpf(t)
        A, B = mp.besselj(0, k * a), mp.bessely(0, k * a)
        u = mp.pi / 2 * (A * mp.bessely(0, k * t) - B * mp.besselj(0, k * t))
        ut = mp.pi * k / 2 * (-A * mp.bessely(1, k * t) + B * mp.besselj(1, k * t))
        return u, ut

    # ---------------- fields on a theta grid ----------------
    def _assemble(self, t, theta, u, ut, lib):
        """lib provides cos, sin, cosh, sinh, log, exp acting on arrays of theta's dtype."""
        k0 = self.k0
        s, g = self.sigma, self.g
        cos_t, sin_t = lib.cos(k0 * theta), lib.sin(k0 * theta)
        w = self.eps * u * cos_t
        w_t = self.eps * ut * cos_t
        w_th = -self.eps * k0 * u * sin_t
        F = lib.cosh(s * w) + (g / s) * lib.sinh(s * w)
        P_w = (s * lib.sinh(s * w) + g * lib.cosh(s * w)) / F
        P = -self.P0 - lib.log(F) - lib.log(t)
        Pt = -P_w * w_t - 1 / t
        Pth = -P_w * w_th
        C = self.C
        Q = C * self.eps * t * ut * sin_t / k0
        Qt = C * t * w_th
        Qth = C * t * w_t
        e2P = lib.exp(2 * P)
        return dict(P=P, Pt=Pt, Pth=Pth, Q=Q, Qt=Qt, Qth=Qth, e2P=e2P, w=w)

    def fields(self, t, theta):
        u, ut = self.seed_phase(t)
        return self._assemble(float(t), np.asarray(theta, dtype=np.float64), u, ut, np)

    def fields_ld(self, t, theta):
        """Binary128 background: Bessel values from mpmath (dps>=40), rest in longdouble."""
        with mp.workdps(40):
            t_mp = mp.mpf(t) if not isinstance(t, (np.floating,)) else mp.mpf(
                np.format_float_scientific(t, precision=40, unique=False))
            u, ut = self.seed_phase_mp(t_mp)
            u_ld = np.longdouble(mp.nstr(u, 40))
            ut_ld = np.longdouble(mp.nstr(ut, 40))
            t_ld = np.longdouble(mp.nstr(t_mp, 40))
        self_ld = _LDParams(self)
        return self_ld.assemble(t_ld, np.asarray(theta, dtype=np.longdouble), u_ld, ut_ld)


class _LDParams:
    """Same formulas with every parameter promoted to binary128."""

    def __init__(self, bg):
        self.k0 = bg.k0
        self.eps = np.longdouble(repr(bg.eps))
        self.P0 = np.longdouble(repr(bg.P0))
        self.g = np.longdouble(repr(bg.g))
        self.q = np.longdouble(repr(bg.q))
        self.sigma = np.sqrt(self.g * self.g + self.q * self.q)
        self.C = self.q * np.exp(self.P0)

    def assemble(self, t, theta, u, ut):
        k0 = self.k0
        s, g = self.sigma, self.g
        cos_t, sin_t = np.cos(k0 * theta), np.sin(k0 * theta)
        w = self.eps * u * cos_t
        w_t = self.eps * ut * cos_t
        w_th = -self.eps * k0 * u * sin_t
        F = np.cosh(s * w) + (g / s) * np.sinh(s * w)
        P_w = (s * np.sinh(s * w) + g * np.cosh(s * w)) / F
        P = -self.P0 - np.log(F) - np.log(t)
        Pt = -P_w * w_t - 1 / t
        Pth = -P_w * w_th
        Q = self.C * self.eps * t * ut * sin_t / k0
        Qt = self.C * t * w_th
        Qth = self.C * t * w_t
        e2P = np.exp(2 * P)
        return dict(P=P, Pt=Pt, Pth=Pth, Q=Q, Qt=Qt, Qth=Qth, e2P=e2P, w=w)


def first_node_gap(bg, lo=None, hi=None):
    """First positive t-a with u(t)=0 (the resonant nodal gap)."""
    from scipy.optimize import brentq
    k = bg.k0
    lo = 0.5 * math.pi / k if lo is None else lo
    hi = 1.5 * math.pi / k if hi is None else hi
    return brentq(lambda d: bg.seed_phase(bg.a + d)[0], lo, hi, xtol=1e-15)
