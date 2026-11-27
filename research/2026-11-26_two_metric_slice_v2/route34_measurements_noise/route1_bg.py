"""Route 1's certified common background (v2 campaign), at its initial slice a = 2:
P = 1/5 + eps cos th, Q = eps sin th, P_t = -v*/a = -1/4, Q_t = 0 (winding K = 1, v* = 1/2); delay d = pi/4.
The background is evolved numerically (no closed form). Interfaces: v1 Forward / ConfigJacobian (a, initial_state) and
v2core (state(t, n) at t = a only).
"""
import math

import numpy as np


class Route1BG:
    name = "route1_near_vertical"

    def __init__(self, eps, a=2.0, Ph=0.2, vstar=0.5, K=1):
        self.eps, self.a, self.Ph, self.vstar, self.K = float(eps), float(a), float(Ph), float(vstar), int(K)

    def describe(self):
        return {"background": self.name, "a": self.a, "P_h(a)": self.Ph, "eps": self.eps, "v_star": self.vstar,
                "winding": self.K, "delay": math.pi / 4}

    def fields_a(self, th):
        P = self.Ph + self.eps * np.cos(self.K * th)
        Q = self.eps * np.sin(self.K * th)
        Pt = np.full_like(th, -self.vstar / self.a)
        Qt = np.zeros_like(th)
        return P, Pt, Q, Qt

    def initial_state(self, th):
        P, Pt, Q, Qt = self.fields_a(th)
        return np.stack([P, Pt, Q, Qt]), np.zeros_like(th)

    def state(self, t, n):
        assert abs(t - self.a) < 1e-15
        th = 2 * math.pi * np.arange(n) / n
        return np.stack(self.fields_a(th))
