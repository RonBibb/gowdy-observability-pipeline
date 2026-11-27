"""Route H2C: float falsification test of the two-harmonic B^m bootstrap (numerically observed).

Evolves the full Gowdy background from the two-harmonic data (pseudo-spectral, n points, DOP853), subtracts the exact
linear modes (route 1's Z1 for both harmonics) and measures the B^m norm of the remainder summed over the four Riemann
variables a+- = (V - 1/2 - V1) +- (W - W1), b+- = (X - X1) +- (Y - Y1), divided by eps^2, as a function of t on
[2, 2 + d]. Every value must stay below the certified r*_m of h2c_lib.rstar_two (out/halfturn_e*.json "rstar").

usage: python -B h2c_bootstrap_check.py EPS LAM D n OUT_JSON
"""
import json
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp

A = 2.0


def main(eps, lam, d, n, out):
    eta = lam * eps
    th = 2 * np.pi * np.arange(n) / n
    k = np.fft.fftfreq(n, 1.0 / n)
    ik = 1j * k
    ik[n // 2] = 0
    k2 = -(k ** 2)

    def dth(f, m=1):
        return np.real(np.fft.ifft((ik ** m) * np.fft.fft(f)))

    def rhs(t, y):
        P, Pt, Q, Qt = y.reshape(4, n)
        Pth, Qth = dth(P), dth(Q)
        Pxx = np.real(np.fft.ifft(k2 * np.fft.fft(P)))
        Qxx = np.real(np.fft.ifft(k2 * np.fft.fft(Q)))
        E = np.exp(2 * P)
        return np.concatenate([Pt, -Pt / t + Pxx + E * (Qt ** 2 - Qth ** 2), Qt,
                               -Qt / t + Qxx - 2 * (Pt * Qt - Pth * Qth)])

    P0 = 0.2 + eps * np.cos(th) + eta * np.cos(2 * th)
    Q0 = eps * np.sin(th) + eta * np.sin(2 * th)
    y0 = np.concatenate([P0, np.full(n, -0.25), Q0, np.zeros(n)])
    ts = np.linspace(A, A + d, 41)
    sol = solve_ivp(rhs, (A, A + d), y0, method="DOP853", rtol=1e-12, atol=1e-15, t_eval=ts)
    assert sol.success
    pk = {}
    for kk in (1, 2):
        s = solve_ivp(lambda t, y: [y[1], -y[1] / t - kk * kk * y[0]], (A, A + d), [1.0, 0.0], rtol=1e-12,
                      atol=1e-15, t_eval=ts, dense_output=False)
        pk[kk] = (s.y[0], s.y[1])
    ep0 = math.exp(0.2) * math.sqrt(A)
    wm = lambda m: ((np.abs(k) + np.sqrt(k ** 2 + 4)) / 2) ** m
    res = {m: [] for m in range(5)}
    for i, t in enumerate(ts):
        P, Pt, Q, Qt = sol.y[:, i].reshape(4, n)
        Pth, Qth = dth(P), dth(Q)
        eP = np.exp(P)
        V, W, X, Y = -t * Pt, t * Pth, -t * eP * Qt, t * eP * Qth
        p1, dp1 = pk[1][0][i], pk[1][1][i]
        p2, dp2 = pk[2][0][i], pk[2][1][i]
        s_ = t - A
        V1 = -t * (eps * dp1 * np.cos(th) + eta * dp2 * np.cos(2 * th))
        W1 = -t * (eps * p1 * np.sin(th) + 2 * eta * p2 * np.sin(2 * th))
        X1 = ep0 * math.sqrt(t) * (eps * math.sin(s_) * np.sin(th) + 2 * eta * math.sin(2 * s_) * np.sin(2 * th))
        Y1 = ep0 * math.sqrt(t) * (eps * math.cos(s_) * np.cos(th) + 2 * eta * math.cos(2 * s_) * np.cos(2 * th))
        RV, RW, RX, RY = V - 0.5 - V1, W - W1, X - X1, Y - Y1
        comps = [RV + RW, RV - RW, RX + RY, RX - RY]
        for m in range(5):
            tot = sum(float(np.sum(wm(m) * np.abs(np.fft.fft(c) / n))) for c in comps)
            res[m].append(tot / eps ** 2)
    out_d = dict(eps=eps, lam=lam, d=d, n=n, max_rho_over_eps2={m: max(v) for m, v in res.items()},
                 at_c={m: v[-1] for m, v in res.items()})
    json.dump(out_d, open(out, "w"), indent=1)
    print(json.dumps(out_d))


if __name__ == "__main__":
    a = sys.argv
    main(float(a[1]), float(a[2]), float(eval(a[3].replace("pi", "math.pi"))), int(a[4]), a[5])
