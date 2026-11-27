"""Route H2: delays where the true terminal tangent of the two-harmonic background vanishes at x = 0 or pi
(numerically observed).

usage: python -B h2_walls.py M2_DIR OUT_JSON LAM EPS [EPS ...]
By the parity of the data (P even, Q odd in theta, preserved by the Gowdy equations), P_theta(c, 0) = P_theta(c, pi) = 0
for every c, so U_theta(c, 0) = 0 exactly when Q_theta(c, 0) = 0 (likewise at pi). Q_theta(c, 0) and Q_theta(c, pi) are
sampled along one background evolution (M2's m2_terminal.rhs: n = 64 spectral, DOP853 rtol 1e-13, atol 1e-15) on a
delay grid around the leading-order walls d_-+ (roots of cos d +- 2 lam cos 2d = 0) and their sign changes are refined
by Brent's method on cubic interpolants of dense output. Reported: the leading roots, the evolved roots, and their
difference divided by eps.
"""
import json
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, sys.argv[1])
import m2_terminal as T  # noqa: E402


def qth_at(state, x):
    P, Pt, Q, Qt = state.reshape(4, T.N)
    S = np.fft.fft(Q)
    Qth = np.real(np.fft.ifft(T.IK * S))
    F = np.fft.rfft(Qth)
    return float(T.trig_eval(F, np.array([x]))[0])


def main(out, lam, eps_list):
    f_m = lambda d: math.cos(d) + 2 * lam * math.cos(2 * d)
    f_p = lambda d: math.cos(d) - 2 * lam * math.cos(2 * d)
    lead = {"d_minus": brentq(f_m, 1.3, math.pi / 2), "d_plus": brentq(f_p, math.pi / 2, 1.9)}
    rec = {"lam": lam, "leading": lead, "eps": []}
    for eps in eps_list:
        eta = lam * eps
        P = T.PH + eps * np.cos(T.TH) + eta * np.cos(2 * T.TH)
        Q = eps * np.sin(T.TH) + eta * np.sin(2 * T.TH)
        y0 = np.concatenate([P, np.full(T.N, -0.25), Q, np.zeros(T.N)])
        sol = solve_ivp(T.rhs, (T.A0, T.A0 + 1.75), y0, method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
        assert sol.success
        row = {"eps": eps}
        for name, x, d0 in (("d_minus", 0.0, lead["d_minus"]), ("d_plus", math.pi, lead["d_plus"])):
            g = lambda d: qth_at(sol.sol(T.A0 + d), x)
            grid = np.linspace(d0 - 0.02, d0 + 0.02, 81)
            vals = [g(d) for d in grid]
            roots = [brentq(g, grid[i], grid[i + 1], xtol=1e-14) for i in range(len(grid) - 1)
                     if vals[i] * vals[i + 1] < 0]
            row[name] = {"x": x, "roots": roots, "shift_over_eps": [(r - d0) / eps for r in roots]}
        rec["eps"].append(row)
        print(json.dumps(row), flush=True)
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[2], float(sys.argv[3]), [float(x) for x in sys.argv[4:]])
