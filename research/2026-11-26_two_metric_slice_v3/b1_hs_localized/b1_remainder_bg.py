"""Route B1: accurate evolved terminal tangent through the remainder equations (numerically observed).

The full-state evolution (b1_tlevel_sweep.evolve_background) computes u = P - P_h - L ~ eps^2 as a difference, so
V = U_th(c)/eps carries an absolute error ~ rtol/eps ~ 1e-9, which the H^3 weights amplify. Here the remainder is
evolved directly (H2 section 2):
    u_tt + u_t/t - u_thth = e^{2P} (Q_t^2 - Q_th^2),   w_tt - w_thth = -2 (L_t + u_t) Q_t + 2 P_th Q_th,
P = P_h + L + u, Q = M + w, L = eps p1 cos th + eta p2 cos 2th, M = eps q1 sin th + eta q2 sin 2th,
p_k(t) = (pi k a/2)[J1(ka) Y0(kt) - Y1(ka) J0(kt)], q_k = cos(k(t - a)), zero data for u, w at t = a.
Then V = (L_th + u_th, e^P (M_th + w_th))/eps with relative accuracy ~ rtol.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, y0, y1

A0 = 2.0


def pk_and_d(k, t, a=A0):
    c0 = math.pi * k * a / 2
    p = c0 * (j1(k * a) * y0(k * t) - y1(k * a) * j0(k * t))
    dp = -k * c0 * (j1(k * a) * y1(k * t) - y1(k * a) * j1(k * t))
    return p, dp


def evolve_remainder(eps, lam, c, nbg=128, rtol=1e-11):
    eta = lam * eps
    th = 2 * math.pi * np.arange(nbg) / nbg
    kb = np.fft.fftfreq(nbg, 1.0 / nbg)
    ik = 1j * kb
    ik[nbg // 2] = 0
    mk2 = -kb ** 2
    cs1, sn1, cs2, sn2 = np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)

    def lin(t):
        p1, dp1 = pk_and_d(1, t)
        p2, dp2 = pk_and_d(2, t)
        q1, dq1 = math.cos(t - A0), -math.sin(t - A0)
        q2, dq2 = math.cos(2 * (t - A0)), -2 * math.sin(2 * (t - A0))
        L = eps * p1 * cs1 + eta * p2 * cs2
        Lt = eps * dp1 * cs1 + eta * dp2 * cs2
        Lth = -eps * p1 * sn1 - 2 * eta * p2 * sn2
        M = eps * q1 * sn1 + eta * q2 * sn2
        Mt = eps * dq1 * sn1 + eta * dq2 * sn2
        Mth = eps * q1 * cs1 + 2 * eta * q2 * cs2
        return L, Lt, Lth, M, Mt, Mth

    def rhs(t, y):
        u, ut, w, wt = y.reshape(4, nbg)
        L, Lt, Lth, M, Mt, Mth = lin(t)
        Su, Sw = np.fft.fft(u), np.fft.fft(w)
        uth, wth = np.real(np.fft.ifft(ik * Su)), np.real(np.fft.ifft(ik * Sw))
        uxx, wxx = np.real(np.fft.ifft(mk2 * Su)), np.real(np.fft.ifft(mk2 * Sw))
        Ph = 0.2 - 0.5 * math.log(t / A0)
        P = Ph + L + u
        Qt, Qth, Pth = Mt + wt, Mth + wth, Lth + uth
        Nu = np.exp(2 * P) * (Qt * Qt - Qth * Qth)
        Nw = -2 * (Lt + ut) * Qt + 2 * Pth * Qth
        return np.concatenate([ut, -ut / t + uxx + Nu, wt, wxx + Nw])

    y0v = np.zeros(4 * nbg)
    scale = eps * eps
    sol = solve_ivp(rhs, (A0, c), y0v, method="DOP853", rtol=rtol, atol=1e-6 * scale * rtol, t_eval=[c])
    assert sol.success
    u, ut, w, wt = sol.y[:, -1].reshape(4, nbg)
    L, Lt, Lth, M, Mt, Mth = lin(c)
    Su, Sw = np.fft.fft(u), np.fft.fft(w)
    uth, wth = np.real(np.fft.ifft(ik * Su)), np.real(np.fft.ifft(ik * Sw))
    P = 0.2 - 0.5 * math.log(c / A0) + L + u
    V1 = (Lth + uth) / eps
    V2 = np.exp(P) * (Mth + wth) / eps
    return th, V1, V2


def hook_factory(cache, nbg=128):
    def hook(eps, lam, d, th_fine):
        key = (eps, lam, d)
        if key not in cache:
            th, V1, V2 = evolve_remainder(eps, lam, A0 + d, nbg)
            cache[key] = (np.fft.fft(V1) / nbg, np.fft.fft(V2) / nbg)
        F1, F2 = cache[key]
        n = len(th_fine)
        out = []
        for F in (F1, F2):
            Z = np.zeros(n, dtype=complex)
            h = nbg // 2
            Z[:h] = F[:h]
            Z[-h + 1:] = F[-h + 1:]
            out.append(np.real(np.fft.ifft(Z) * n))
        return out[0], out[1]
    return hook
