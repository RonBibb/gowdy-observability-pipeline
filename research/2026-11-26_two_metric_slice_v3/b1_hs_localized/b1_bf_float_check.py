"""Route B1F (wave D): float check of the explicit second-order tangent (numerically observed).
Full nonlinear Gowdy system, pseudo-spectral in theta (N points), DOP853, from a = 2 to c = 2 + pi/2 with H2C's data
(P = 1/5 + eps h, P_t = -1/(2a), Q = eps htil, Q_t = 0). Reports (U_th(c) - eps U_1,th(c))/eps^2 as Fourier
coefficients (P_th: sin modes, e^P Q_th: cos modes), to compare with eps V2 of b1_bf_second_order.py; and the observed
jets of the remainder.
usage: python -B b1_bf_float_check.py EPS N OUT_JSON
"""
import json
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, y0, y1

LAM = 0.03
A = 2.0
D = np.pi / 2
C = A + D


def bessel_mode(k, t):
    """y'' + y'/t + k^2 y = 0, y(a) = 1, y'(a) = 0: y = c1 J0(kt) + c2 Y0(kt)."""
    M = np.array([[j0(k * A), y0(k * A)], [-k * j1(k * A), -k * y1(k * A)]])
    c1, c2 = np.linalg.solve(M, np.array([1.0, 0.0]))
    return c1 * j0(k * t) + c2 * y0(k * t), -k * (c1 * j1(k * t) + c2 * y1(k * t))


def main(eps, N, out):
    t0 = time.time()
    th = 2 * np.pi * np.arange(N) / N
    k = np.fft.fftfreq(N, 1.0 / N)

    def dth(f, n=1):
        return np.real(np.fft.ifft((1j * k) ** n * np.fft.fft(f)))

    def rhs(t, y):
        P, Pt, Q, Qt = y.reshape(4, N)
        Pth, Qth = dth(P), dth(Q)
        Ptt = -Pt / t + dth(P, 2) + np.exp(2 * P) * (Qt ** 2 - Qth ** 2)
        Qtt = -Qt / t + dth(Q, 2) - 2 * (Pt * Qt - Pth * Qth)
        return np.concatenate([Pt, Ptt, Qt, Qtt])

    h = np.cos(th) + LAM * np.cos(2 * th)
    ht = np.sin(th) + LAM * np.sin(2 * th)
    y0v = np.concatenate([0.2 + eps * h, -np.ones(N) / (2 * A), eps * ht, np.zeros(N)])
    sol = solve_ivp(rhs, (A, C), y0v, method="DOP853", rtol=1e-13, atol=1e-16, t_eval=[C])
    P, Pt, Q, Qt = sol.y[:, -1].reshape(4, N)
    U1 = dth(P)
    U2 = np.exp(P) * dth(Q)
    p1c, _ = bessel_mode(1.0, C)
    p2c, _ = bessel_mode(2.0, C)
    EPc = np.exp(0.2) * np.sqrt(2 / C)
    V0_1 = -p1c * np.sin(th) - 2 * LAM * p2c * np.sin(2 * th)
    V0_2 = EPc * (np.cos(D) * np.cos(th) + 2 * LAM * np.cos(2 * D) * np.cos(2 * th))
    R1 = (U1 / eps - V0_1) / eps
    R2 = (U2 / eps - V0_2) / eps
    F1 = np.fft.rfft(R1) / N * 2
    F2 = np.fft.rfft(R2) / N * 2
    jets = []
    for j in range(4):
        jets.append([float(np.max(np.abs(dth(R1, j)))), float(np.max(np.abs(dth(R2, j))))])
    res = dict(eps=eps, N=N, nfev=int(sol.nfev), status=int(sol.status),
               R_over_eps2_P_th_sin_coeffs={str(m): float(-F1[m].imag) for m in range(1, 9)},
               R_over_eps2_ePQ_th_cos_coeffs={str(m): float(F2[m].real) for m in range(0, 9)},
               sup_dj_R_over_eps2=jets, wall_s=time.time() - t0,
               label="numerically observed (float, full nonlinear system)")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
