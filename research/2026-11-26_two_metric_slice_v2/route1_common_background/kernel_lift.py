"""Lift of the eps = 0 kernel: how much the two metrics see, and how much the tail fields move (route 1, v2).

At eps = 0 (homogeneous background, v* = 1/2, d = pi/4) the transverse velocity f = (0, cos k th), k in 4Z \\ {0},
leaves both full metrics unchanged at first order, while (analytic, flat wave dQ_tt = dQ_thth in t)
    dq = -e^{-P_h(a)} sin(k a)/k cos k th,   dPi_inf = -a e^{P_h(a)} cos(k a) cos k th,   dv = dp = dlambda_inf = 0.
For eps > 0 this script measures, by the complex step, the observation norm of the same f in the norms of the
composition (s = 3: orbit fields in H^4, dlambda_th(c) in H^3) per unit ||f||_{H^3}.
The ratio (tail-field response)/(observation response) is a lower bound for the composed linear Lipschitz constant
up to the O(eps) change of the tail response (numerically observed).

Usage: python -B kernel_lift.py K a Ph eps_list N k_list
"""
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp

from nv_numeric import initial, make_rhs


def observe(K, a, ph, eps, N, f2, s=3, max_step=0.002):
    d = math.pi / (4 * K)
    c = a + d
    rhs = make_rhs(N)
    h = 1e-30
    _, yy = initial(K, a, ph, eps, N, dX=-a * f2 * 1j * h)
    sol = solve_ivp(rhs, (a, c), yy, method="DOP853", rtol=1e-12, atol=1e-14, max_step=max_step)
    yc = sol.y[:, -1]
    V, W, X, Y, P, Q = np.real(yc).reshape(6, N)
    dV, dW, dX, dY, dP, dQ = (np.imag(yc) / h).reshape(6, N)
    kk = np.fft.fftfreq(N, 1.0 / N)
    wts = 1 + kk ** 2

    def hs(g, m):
        cf = np.fft.fft(g) / N
        return float(np.sqrt(np.sum(np.abs(cf) ** 2 * wts ** m)))
    orbit = math.hypot(hs(dP, s + 1), hs(np.exp(P) * dQ, s + 1))
    dlam = hs(2 * (dV * W + V * dW + dX * Y + X * dY) / c, s)
    return orbit, dlam


if __name__ == "__main__":
    K = int(sys.argv[1])
    a = float(Fraction(sys.argv[2]))
    ph = float(Fraction(sys.argv[3]))
    eps_list = [float(Fraction(x)) for x in sys.argv[4].split(",")]
    N = int(sys.argv[5])
    ks = [int(x) for x in sys.argv[6].split(",")]
    t0 = time.time()
    th = 2 * np.pi * np.arange(N) / N
    rows = []
    for k in ks:
        f2 = np.cos(k * th)
        fnorm = (1 + k * k) ** 1.5 / math.sqrt(2)                 # ||cos k th||_{H^3}
        dq = math.exp(-ph) * abs(math.sin(k * a)) / k               # ||dq||_{H^3} / ||f||_{H^3}
        dPi = a * math.exp(ph) * abs(math.cos(k * a)) / (1 + k * k)  # ||dPi_inf||_{H^1} / ||f||_{H^3}
        for eps in eps_list:
            orbit, dlam = observe(K, a, ph, eps, N, f2)
            obs = math.hypot(orbit, dlam) / fnorm
            rows.append({"k": k, "eps": eps, "obs_gain_s3": obs, "obs_gain_over_eps": obs / eps if eps else None,
                         "tail_dq_H3_per_f": dq, "tail_dPi_H1_per_f": dPi,
                         "composed_lower_estimate_q": dq / obs if obs > 0 else None,
                         "eps_times_composed_lower_estimate_q": eps * dq / obs if obs > 0 else None})
            print(json.dumps(rows[-1]), file=sys.stderr)
    print(json.dumps({"K": K, "a": a, "P_h(a)": ph, "N": N, "rows": rows, "wall_seconds": time.time() - t0}, indent=1))
