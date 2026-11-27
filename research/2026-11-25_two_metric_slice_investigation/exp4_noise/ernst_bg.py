"""Exact Gowdy-to-Ernst background at its common initial node (my implementation from the manuscript TeX).

exact_inhomogeneous.tex eq. (invisible): seed phase w = eps u(t) cos(k0 th), u(a) = 0, a u'(a) = 1,
  u(t) = (pi/2)[J0(k a) Y0(k t) - Y0(k a) J0(k t)].
Seed geodesic through (P0, Q0) with frame tangent (g, q), speed sigma = hypot(g, q): P_seed = P0 + log F(w),
  F(w) = cosh(sigma w) + (g/sigma) sinh(sigma w); seed metric sources -sigma^2 t (w_t^2 + w_th^2), -2 sigma^2 t w_t w_th.
rank_two.tex eq. (ernst) (tilde fields, written without tildes):
  P = -P_seed - log t,  Q_t = C t w_th,  Q_th = C t w_t,  lambda = lambda_seed - 2 P_seed - log t + C0,  C = q e^{P0}.
  Hence Q = C eps t u'(t) sin(k0 th)/k0 (Bessel equation), P_t = -P_w w_t - 1/t, P_w = (sigma sinh + g cosh)/F.
The branch is the sign of g. Velocities are measured in the frame (e_P, e_Q); frame angle 0 (CoordinateFrame-like).
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.special import j0, j1, y0, y1

GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def golden_delay(m):
    return math.pi / (m + GOLDEN)


class ErnstNode:
    name = "ernst_node"

    def __init__(self, a=1.6, k0=4, eps=0.12, P0=0.2, g=0.55, q=0.37):
        self.a, self.k0, self.eps, self.P0, self.g, self.q = float(a), int(k0), eps, P0, g, q
        self.sigma = math.hypot(g, q)
        self.C = q * math.exp(P0)

    def describe(self):
        return {"background": self.name, "a": self.a, "winding": self.k0, "eps": self.eps, "P0": self.P0,
                "g": self.g, "q": self.q, "branch": "+" if self.g > 0 else "-"}

    def seed(self, t):
        k, a = self.k0, self.a
        A, B = j0(k * a), y0(k * a)
        u = 0.5 * math.pi * (A * y0(k * t) - B * j0(k * t))
        ut = 0.5 * math.pi * k * (-A * y1(k * t) + B * j1(k * t))
        return u, ut

    def fields(self, t, theta):
        u, ut = self.seed(t)
        k0, s, g = self.k0, self.sigma, self.g
        c, sn = np.cos(k0 * theta), np.sin(k0 * theta)
        w, wt, wth = self.eps * u * c, self.eps * ut * c, -self.eps * k0 * u * sn
        F = np.cosh(s * w) + (g / s) * np.sinh(s * w)
        Pw = (s * np.sinh(s * w) + g * np.cosh(s * w)) / F
        P = -self.P0 - np.log(F) - math.log(t)
        Pt = -Pw * wt - 1.0 / t
        Q = self.C * self.eps * t * ut * sn / k0
        Qt = self.C * t * wth
        lam_theta = -2.0 * self.sigma ** 2 * t * wt * wth - 2.0 * Pw * wth   # seed source minus 2 P_seed,theta
        return {"P": P, "Pt": Pt, "Q": Q, "Qt": Qt, "lam_theta": lam_theta, "logF": np.log(F)}

    def initial_state(self, theta):
        f = self.fields(self.a, theta)
        return np.stack([f["P"], f["Pt"], f["Q"], f["Qt"]]), np.zeros_like(theta)

    def lambda_mean_change(self, c, n=4096):
        """Exact mean lambda(c) - mean lambda(a) (common initial anchor), from the seed relation."""
        k0 = self.k0
        integrand = lambda t: t * (self.seed(t)[1] ** 2 + k0 * k0 * self.seed(t)[0] ** 2) / 2.0
        seed_part = -self.sigma ** 2 * self.eps ** 2 * quad(integrand, self.a, c, epsabs=1e-15, epsrel=1e-14,
                                                            limit=200)[0]
        th = 2.0 * math.pi * np.arange(n) / n
        logF_c = float(np.mean(self.fields(c, th)["logF"]))
        return seed_part - 2.0 * logF_c - math.log(c / self.a)


class ShiftedVelocity:
    """A background whose initial velocity is shifted by f = (f_P, f_Q) in the frame (e_P, e_Q)."""

    def __init__(self, inner, f):
        self.inner, self.f, self.a = inner, f, inner.a

    def initial_state(self, theta):
        state, chi = self.inner.initial_state(theta)
        state = state.copy()
        state[1] += self.f[0]
        state[3] += np.exp(-state[0]) * self.f[1]
        return state, chi
