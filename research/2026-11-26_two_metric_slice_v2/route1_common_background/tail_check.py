"""Float check of the tail side on the primary background (route 1, v2; numerically observed only).

Integrates the first-order system of low_velocity_tail.tex in tau from tau0 = -log a to tau0 + T, with
P_tau = V, Q_tau = e^{-P} X, lambda_tau = V^2 + W^2 + X^2 + Y^2 (lambda_th = 2(VW + XY) at tau0, anchor 0), and reports:
- ||Z(tau)||_{H^3} along the way against ||Z(tau0)||_{H^3} (the proposition's energy inequality says it cannot grow);
- the five fields at the end (v ~ V, p ~ P - rV, q ~ Q, lambda_inf ~ lambda - rV^2, Pi_inf ~ e^P X) and their change
  over the last 5 units of r;
- the momentum identity d_th lambda_inf = 2 v d_th p + 2 Pi_inf d_th q;
- by the complex step, the response of (v, p, q, lambda_inf, Pi_inf) to the velocity f = (0, cos 4 th) per unit
  ||f||_{H^3} (the eps = 0 kernel direction), to compare with the analytic eps = 0 values 0 and 0.2025 (q).

Usage: python -B tail_check.py eps T N
"""
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp


def run(eps, T, N, a=2.0, ph=0.2, K=1, kdir=4):
    tau0 = -math.log(a)
    th = 2 * np.pi * np.arange(N) / N
    kr = np.arange(N // 2 + 1, dtype=float)
    kr[-1] = 0.0

    def deriv(g):
        return np.fft.irfft(1j * kr * np.fft.rfft(g), n=N)

    def dth(f):
        return deriv(f.real) + 1j * deriv(f.imag)

    def rhs(tau, y):
        V, W, X, Y, P, Q, L = y.reshape(7, N)
        e = math.exp(-tau)
        return np.concatenate([e * dth(W) + X * X - Y * Y, e * dth(V) - W, e * dth(Y) - V * X + W * Y,
                               e * dth(X) + (V - 1) * Y - W * X, V, np.exp(-P) * X, V * V + W * W + X * X + Y * Y])

    P = ph + eps * np.cos(K * th)
    Q = eps * np.sin(K * th)
    V = 0.5 + 0 * th
    W = -a * eps * K * np.sin(K * th)
    X = 0 * th
    Y = a * eps * K * np.exp(P) * np.cos(K * th)
    L = eps * (np.cos(K * th) - 1)
    h = 1e-30
    f2 = np.cos(kdir * th)
    fnorm = (1 + kdir ** 2) ** 1.5 / math.sqrt(2)
    y0 = np.concatenate([V, W, X + 1j * h * (-a * f2), Y, P, Q, L]).astype(complex)
    # the velocity change also changes lambda(a) through lambda_th(a) = 2(V W + X Y)/a; with W(a) = -2 eps sin th,
    # Y(a) as above and dX = -a f2: d lambda_th(a) = 2 dX Y / a; integrate with anchor d lambda(a, 0) = 0
    dlth = 2 * (-a * f2) * Y / a
    cf = np.fft.rfft(dlth)
    kk = np.arange(N // 2 + 1)
    prim = np.zeros_like(cf)
    prim[1:] = cf[1:] / (1j * kk[1:])
    dL = np.fft.irfft(prim, n=N)
    dL -= dL[0]
    y0[6 * N:7 * N] += 1j * h * dL
    sol = solve_ivp(rhs, (tau0, tau0 + T), y0, method="DOP853", rtol=1e-12, atol=1e-15, dense_output=True, max_step=0.05)
    kw = np.fft.fftfreq(N, 1.0 / N)
    wts = (1 + kw ** 2) ** 3

    def hs3(*fs):
        return math.sqrt(sum(float(np.sum(np.abs(np.fft.fft(f) / N) ** 2 * wts)) for f in fs))

    def hsm(f, m):
        return math.sqrt(float(np.sum(np.abs(np.fft.fft(f) / N) ** 2 * (1 + kw ** 2) ** m)))

    Z0 = None
    Zmax_ratio = 0.0
    for tau in np.linspace(tau0, tau0 + T, 301):
        Vv, Wv, Xv, Yv = np.real(sol.sol(tau)).reshape(7, N)[:4]
        z = hs3(Vv - 0.5, Wv, Xv, Yv)
        Z0 = z if Z0 is None else Z0
        Zmax_ratio = max(Zmax_ratio, z / Z0)

    def fields(tau):
        y = sol.sol(tau)
        Vv, Wv, Xv, Yv, Pv, Qv, Lv = np.real(y).reshape(7, N)
        dV, dW, dX, dY, dP, dQ, dLv = (np.imag(y) / h).reshape(7, N)
        r = tau - tau0
        F = {"v": Vv, "p": Pv - r * Vv, "q": Qv, "lam": Lv - r * Vv ** 2, "Pi": np.exp(Pv) * Xv}
        dF = {"v": dV, "p": dP - r * dV, "q": dQ, "lam": dLv - 2 * r * Vv * dV, "Pi": np.exp(Pv) * (dP * Xv + dX)}
        return F, dF

    Fe, dFe = fields(tau0 + T)
    Fm, dFm = fields(tau0 + T - 5)
    drift = {k: float(np.max(np.abs(Fe[k] - Fm[k]))) for k in Fe}
    mom = deriv(Fe["lam"]) - 2 * Fe["v"] * deriv(Fe["p"]) - 2 * Fe["Pi"] * deriv(Fe["q"])
    norms = {"v": 2, "p": 2, "q": 3, "lam": 2, "Pi": 1}
    resp = {k: hsm(dFe[k], m) / fnorm for k, m in norms.items()}
    return {"eps": eps, "T": T, "N": N, "Z_H3_tau0": Z0, "max_Z_H3_ratio_over_run": Zmax_ratio,
            "v_range": [float(Fe["v"].min()), float(Fe["v"].max())],
            "field_change_last_5_units": drift,
            "momentum_identity_residual": float(np.max(np.abs(mom))),
            "momentum_identity_scale": float(np.max(np.abs(deriv(Fe["lam"])))),
            "response_per_unit_H3_velocity_cos4": resp,
            "analytic_eps0_q_response": math.exp(-0.2) * abs(math.sin(8)) / 4,
            "analytic_eps0_Pi_response": 2 * math.exp(0.2) * abs(math.cos(8)) / 17}


if __name__ == "__main__":
    t0 = time.time()
    eps_list = [float(Fraction(x)) for x in sys.argv[1].split(",")]
    T, N = float(sys.argv[2]), int(sys.argv[3])
    rows = [run(e, T, N) for e in eps_list]
    print(json.dumps({"rows": rows, "wall_seconds": time.time() - t0}, indent=1))
