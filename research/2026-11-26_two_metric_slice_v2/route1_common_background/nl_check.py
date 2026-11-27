"""Float check of the observation-derivative variation bound (route 1, v2 follow-up; numerically observed).

For f = f_b + r u (unit u in H^s) and unit directions h, computes by the complex step the change of the linearized
observation (dP(c) in H^{s+1}, e^{P_b(c)} dQ(c) in H^{s+1}, dlambda_th(c) in H^s) between f and f_b, per unit r,
to compare with the certified variation-per-radius bound of explicit_constants.json.

Usage: python -B nl_check.py s r eps
"""
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp

from nv_numeric import initial, make_rhs


def obs_derivative(K, a, ph, eps, N, du1, du2, h1, h2, s, max_step=0.002):
    d = math.pi / (4 * K)
    c = a + d
    hs = 1e-30
    _, y0 = initial(K, a, ph, eps, N, dV=-a * (du1 + 1j * hs * h1), dX=-a * (du2 + 1j * hs * h2))
    sol = solve_ivp(make_rhs(N), (a, c), y0, method="DOP853", rtol=1e-12, atol=1e-15, max_step=max_step)
    yc = sol.y[:, -1]
    V, W, X, Y, P, Q = np.real(yc).reshape(6, N)
    dV, dW, dX, dY, dP, dQ = (np.imag(yc) / hs).reshape(6, N)
    dlam = 2 * (dV * W + V * dW + dX * Y + X * dY) / c
    return dP, dQ, dlam


def hs_norm(g, m, N):
    k = np.fft.fftfreq(N, 1.0 / N)
    cf = np.fft.fft(g) / N
    return float(np.sqrt(np.sum(np.abs(cf) ** 2 * (1 + k * k) ** m)))


if __name__ == "__main__":
    s, r, eps = int(sys.argv[1]), float(Fraction(sys.argv[2])), float(Fraction(sys.argv[3]))
    K, a, ph, N = 1, 2.0, 0.2, 64
    th = 2 * np.pi * np.arange(N) / N
    t0 = time.time()

    def unit(g1, g2):
        n = math.sqrt(hs_norm(g1, s, N) ** 2 + hs_norm(g2, s, N) ** 2)
        return g1 / n, g2 / n
    us = {"u_a": unit(np.cos(2 * th), np.sin(3 * th)), "u_b": unit(np.cos(th) + 0.5 * np.sin(4 * th), np.cos(5 * th)),
          "u_c": unit(0 * th, np.cos(4 * th))}
    hs_dirs = {"h_a": unit(np.cos(th), 0 * th), "h_b": unit(0 * th, np.cos(4 * th)), "h_c": unit(np.sin(2 * th), np.cos(3 * th))}
    # background P(c) for the e^{P_b} weight
    _, y0 = initial(K, a, ph, eps, N)
    solb = solve_ivp(make_rhs(N), (a, a + math.pi / 4), y0, method="DOP853", rtol=1e-12, atol=1e-15, max_step=0.002)
    Pb = np.real(solb.y[:, -1]).reshape(6, N)[4]
    rows = []
    for hn, (h1, h2) in hs_dirs.items():
        base = obs_derivative(K, a, ph, eps, N, 0 * th, 0 * th, h1, h2, s)
        for un, (u1, u2) in us.items():
            pert = obs_derivative(K, a, ph, eps, N, r * u1, r * u2, h1, h2, s)
            var = (hs_norm(pert[0] - base[0], s + 1, N) + hs_norm(np.exp(Pb) * (pert[1] - base[1]), s + 1, N)
                   + hs_norm(pert[2] - base[2], s, N))
            rows.append({"h": hn, "u": un, "variation": var, "variation_over_r": var / r})
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    print(json.dumps({"s": s, "r": r, "eps": eps, "rows": rows,
                      "max_variation_over_r": max(x["variation_over_r"] for x in rows), "wall_seconds": time.time() - t0},
                     indent=1))
