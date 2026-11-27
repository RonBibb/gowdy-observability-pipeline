"""Independent float check of the rescaled linearized equation used by prop:ernst-node-metrics (route 1, v2).

On a near-vertical background (evolved numerically) take a linearized variation V by the complex step, form
Z = sqrt(t/c) (dP, e^P dQ) in the frame (d_P, e^{-P} d_Q), and evaluate
    Z_tt - Z_thth + 2 w_t J Z_t - 2 w_th J Z_th + M0 Z,
    M0 = I/(4t^2) + (d_t w_t - d_th w_th) J - (w_t^2 - w_th^2) I - (|U_t|^2 I - U_t U_t^T) + (|U_th|^2 I - U_th U_th^T),
with J = [[0,-1],[1,0]] and the on-shell d_t w_t - d_th w_th = (X(1-V) + W Y)/t^2. Time derivatives by 4th-order
central differences on a dense-output grid. The same residual with the curvature terms' sign flipped is reported as
a discrimination check.

Usage: python -B z_residual.py eps_list
"""
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp

from nv_numeric import initial, make_rhs


def run(eps, K=1, a=2.0, ph=0.2, N=64, h=2e-3):
    d = math.pi / 4
    c = a + d
    th = 2 * np.pi * np.arange(N) / N
    f1 = np.cos(2 * th) + 0.3 * np.sin(th)
    f2 = np.sin(3 * th) + 0.5 * np.cos(th)
    hs = 1e-30
    _, y0 = initial(K, a, ph, eps, N, dV=-a * f1 * 1j * hs, dX=-a * f2 * 1j * hs)
    sol = solve_ivp(make_rhs(N), (a, c), y0, method="DOP853", rtol=1e-13, atol=1e-15, max_step=1e-3, dense_output=True)
    kk = np.fft.fftfreq(N, 1.0 / N)
    kk[N // 2] = 0

    def dth(g):
        return np.real(np.fft.ifft(1j * kk * np.fft.fft(g)))

    def frameZ(t):
        y = sol.sol(t)
        V, W, X, Y, P, Q = np.real(y).reshape(6, N)
        dV, dW, dX, dY, dP, dQ = (np.imag(y) / hs).reshape(6, N)
        Zv = math.sqrt(t / c) * np.array([dP, np.exp(P) * dQ])
        return Zv, (V, W, X, Y, P, Q)

    worst, worst_flip, scale = 0.0, 0.0, 0.0
    for t in np.linspace(a + 3 * h, c - 3 * h, 25):
        Zm2, _ = frameZ(t - 2 * h)
        Zm1, _ = frameZ(t - h)
        Z0, bgf = frameZ(t)
        Zp1, _ = frameZ(t + h)
        Zp2, _ = frameZ(t + 2 * h)
        Zt = (-Zp2 + 8 * Zp1 - 8 * Zm1 + Zm2) / (12 * h)
        Ztt = (-Zp2 + 16 * Zp1 - 30 * Z0 + 16 * Zm1 - Zm2) / (12 * h * h)
        Zth = np.array([dth(Z0[0]), dth(Z0[1])])
        Zthth = np.array([dth(Zth[0]), dth(Zth[1])])
        V, W, X, Y, P, Q = bgf
        wt, wth = -X / t, Y / t
        Ut = -np.array([V, X]) / t
        Uth = np.array([W, Y]) / t
        sig = (X * (1 - V) + W * Y) / t ** 2

        def J(v):
            return np.array([-v[1], v[0]])

        def curv(U, v):           # (|U|^2 I - U U^T) v
            return (U[0] ** 2 + U[1] ** 2) * v - (U[0] * v[0] + U[1] * v[1]) * U

        base = Ztt - Zthth + 2 * wt * J(Zt) - 2 * wth * J(Zth) + Z0 / (4 * t * t) + sig * J(Z0) - (wt ** 2 - wth ** 2) * Z0
        res = base - curv(Ut, Z0) + curv(Uth, Z0)
        res_flip = base + curv(Ut, Z0) - curv(Uth, Z0)
        worst = max(worst, float(np.max(np.abs(res))))
        worst_flip = max(worst_flip, float(np.max(np.abs(res_flip))))
        scale = max(scale, float(np.max(np.abs(Ztt))), float(np.max(np.abs(Z0 / (4 * t * t)))))
    return {"eps": eps, "max_abs_residual": worst, "max_abs_residual_curvature_sign_flipped": worst_flip,
            "scale_max_abs_Ztt": scale, "relative_residual": worst / scale, "relative_flipped": worst_flip / scale}


if __name__ == "__main__":
    t0 = time.time()
    rows = [run(float(Fraction(e))) for e in sys.argv[1].split(",")]
    print(json.dumps({"rows": rows, "wall_seconds": time.time() - t0}, indent=1))
