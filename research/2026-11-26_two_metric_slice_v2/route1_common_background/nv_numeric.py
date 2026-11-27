"""Float cross-check of the near-vertical certificate, plus the linearized two-metric gain (numerically observed).

Pseudo-spectral (N angles, FFT derivative, Nyquist mode zeroed) integration of the first-order system of
low_velocity_tail.tex written in t (V_t = -W_th - (X^2-Y^2)/t, W_t = -V_th + W/t, X_t = -Y_th + (VX-WY)/t,
Y_t = -X_th + ((1-V)Y + WX)/t), together with P_t = -V/t and Q_t = -X e^{-P}/t, by DOP853.
Linearized observations by the complex-step method (exact derivative of the discrete map).

Usage: python -B nv_numeric.py K a Ph eps N gainmodes [eps2 ...]
"""
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, y0, y1


def make_rhs(N):
    kr = np.arange(N // 2 + 1, dtype=float)
    kr[-1] = 0.0

    def deriv(g):
        return np.fft.irfft(1j * kr * np.fft.rfft(g), n=N)

    def dth(f):
        # real and imaginary parts separately: a complex FFT of the real background would leave
        # rounding-level imaginary noise that swamps the 1e-30 complex step
        return deriv(f.real) + 1j * deriv(f.imag)

    def rhs(t, y):
        V, W, X, Y, P, Q = y.reshape(6, N)
        Vt = -dth(W) - (X * X - Y * Y) / t
        Wt = -dth(V) + W / t
        Xt = -dth(Y) + (V * X - W * Y) / t
        Yt = -dth(X) + ((1 - V) * Y + W * X) / t
        Pt = -V / t
        Qt = -X * np.exp(-P) / t
        return np.concatenate([Vt, Wt, Xt, Yt, Pt, Qt])
    return rhs


def initial(K, a, ph, eps, N, dV=None, dX=None):
    th = 2 * np.pi * np.arange(N) / N
    P = ph + eps * np.cos(K * th)
    Q = eps * np.sin(K * th)
    V = 0.5 + 0 * th
    W = -a * eps * K * np.sin(K * th)
    X = 0 * th
    Y = a * eps * K * np.exp(P) * np.cos(K * th)
    y = np.concatenate([V, W, X, Y, P, Q]).astype(complex)
    if dV is not None:
        y[0:N] += dV
    if dX is not None:
        y[2 * N:3 * N] += dX
    return th, y


def p1_fun(K, a):
    M = np.array([[j0(K * a), y0(K * a)], [-K * j1(K * a), -K * y1(K * a)]])
    al, be = np.linalg.solve(M, [1.0, 0.0])
    return (lambda t: al * j0(K * t) + be * y0(K * t)), (lambda t: -K * (al * j1(K * t) + be * y1(K * t)))


def wiener(f):
    return float(np.sum(np.abs(np.fft.fft(f) / f.shape[-1])))


def fine_eval(f, n_fine, shift=0.0):
    """Trigonometric interpolant of real samples f at n_fine points, shifted by 'shift'."""
    N = f.shape[-1]
    c = np.fft.fft(f) / N
    k = np.fft.fftfreq(N, 1.0 / N)
    c = c * np.exp(1j * k * shift)
    big = np.zeros(n_fine, dtype=complex)
    half = N // 2
    big[:half] = c[:half]
    big[-half + 1:] = c[-half + 1:]
    big[half] = 0
    return np.real(np.fft.ifft(big) * n_fine)


def Mt_norm_exact(V, W, X, Y):
    sigma = X * (1 - V) + W * Y
    S11 = 0.25 - 2 * X ** 2 + 2 * Y ** 2
    S22 = 0.25 - (X ** 2 - Y ** 2) - V ** 2 + W ** 2
    S12 = V * X - W * Y
    # exact 2x2 spectral norm of [[S11, S12 - sigma], [S12 + sigma, S22]]
    m = np.stack([np.stack([S11, S12 - sigma], -1), np.stack([S12 + sigma, S22], -1)], -2)
    return np.linalg.norm(m, ord=2, axis=(-2, -1))


def background_check(K, a, ph, eps, N, rtol=1e-13, atol=1e-15):
    d = math.pi / (4 * K)
    c = a + d
    rhs = make_rhs(N)
    th, y0v = initial(K, a, ph, eps, N)
    sol = solve_ivp(rhs, (a, c), y0v, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    p1, dp1 = p1_fun(K, a)
    ep0 = math.exp(ph) * math.sqrt(a)
    rho_max = 0.0
    D0 = 0.0
    D1 = 0.0
    sup_comp = 0.0
    for t in np.linspace(a, c, 401):
        V, W, X, Y, P, Q = np.real(sol.sol(t)).reshape(6, N)
        V1 = -t * dp1(t) * np.cos(K * th)
        W1 = -t * K * p1(t) * np.sin(K * th)
        X1 = K * ep0 * math.sqrt(t) * math.sin(K * (t - a)) * np.sin(K * th)
        Y1 = K * ep0 * math.sqrt(t) * math.cos(K * (t - a)) * np.cos(K * th)
        RV, RW, RX, RY = V - 0.5 - eps * V1, W - eps * W1, X - eps * X1, Y - eps * Y1
        rho = wiener(RV + RW) + wiener(RV - RW) + wiener(RX + RY) + wiener(RX - RY)
        rho_max = max(rho_max, rho)
        sup_comp = max(sup_comp, *(float(np.max(np.abs(f))) for f in (RV, RW, RX, RY)))
        nf = 2048
        Vf, Wf, Xf, Yf = (fine_eval(f, nf) for f in (V, W, X, Y))
        D0 = max(D0, float(np.max(Mt_norm_exact(Vf, Wf, Xf, Yf))) / t ** 2)
        D1 = max(D1, 2 * float(np.max(np.hypot(Xf, Yf))) / t)
    V, W, X, Y, P, Q = np.real(sol.sol(c)).reshape(6, N)
    nf = 1 << 15
    Wc, Yc = fine_eval(W, nf), fine_eval(Y, nf)
    Ws, Ys = fine_eval(W, nf, 2 * d), fine_eval(Y, nf, 2 * d)
    n1 = np.hypot(Wc, Yc)
    n2 = np.hypot(Ws, Ys)
    s2d = float(np.max(np.abs(Wc * Ws + Yc * Ys) / (n1 * n2)))
    minU = float(np.min(n1)) / c
    lhs = math.sqrt((1 - s2d) / 2)
    rhs_ = 2 * (math.exp(2 * d * (d * D0 + D1)) - 1)
    # constraint propagation check: W - t P_th and Y - t e^P Q_th at c
    kk = np.fft.fftfreq(N, 1.0 / N)
    Pth = np.real(np.fft.ifft(1j * kk * np.fft.fft(P)))
    Qth = np.real(np.fft.ifft(1j * kk * np.fft.fft(Q)))
    cons = max(float(np.max(np.abs(W - c * Pth))), float(np.max(np.abs(Y - c * np.exp(P) * Qth))))
    return {"eps": eps, "N": N, "nfev": int(sol.nfev), "remainder_wiener_max_over_t": rho_max,
            "remainder_wiener_over_eps2": rho_max / eps ** 2, "remainder_sup_component_max": sup_comp,
            "s_2d_sampled": s2d, "min_abs_U_theta_c_sampled": minU, "D0_sampled": D0, "D1_sampled": D1,
            "ratio_from_sampled_quantities": lhs / rhs_, "constraint_residual_c": cons,
            "spectrum_tail_c": float(np.max(np.abs(np.fft.fft(Y)[N // 4:3 * N // 4]) / N))}


def linearized_gain(K, a, ph, eps, N, M, rtol=1e-12, atol=1e-14, s=0, max_step=0.004):
    """Smallest gain of f -> ((dP, e^P dQ)(c) in H^{s+1}, dlambda_th(c) in H^s), f in H^s, modes |k| <= M.

    The step is capped (max_step) because the 1e-30 imaginary part is not seen by the error control,
    so its high modes must be resolved by the step size the cap imposes.
    """
    d = math.pi / (4 * K)
    c = a + d
    rhs = make_rhs(N)
    th = 2 * np.pi * np.arange(N) / N
    h = 1e-30
    kk = np.fft.fftfreq(N, 1.0 / N)
    wts = (1 + kk ** 2)
    cols = []
    labels = []
    basis = [("1", np.ones(N), 1.0)]
    for k in range(1, M + 1):
        basis.append((f"cos{k}", math.sqrt(2) * np.cos(k * th), (1 + k * k) ** (s / 2)))
        basis.append((f"sin{k}", math.sqrt(2) * np.sin(k * th), (1 + k * k) ** (s / 2)))
    Pa = ph + eps * np.cos(K * th)
    for comp in (0, 1):
        for name, b, norm_s in basis:
            f = b / norm_s                          # unit H^s norm
            if comp == 0:
                _, yy = initial(K, a, ph, eps, N, dV=-a * f * 1j * h)       # dP_t = f
            else:
                _, yy = initial(K, a, ph, eps, N, dX=-a * f * 1j * h)       # e^P dQ_t = f
            sol = solve_ivp(rhs, (a, c), yy, method="DOP853", rtol=rtol, atol=atol, max_step=max_step)
            yc = sol.y[:, -1]
            V, W, X, Y, P, Q = np.real(yc).reshape(6, N)
            dV, dW, dX, dY, dP, dQ = (np.imag(yc) / h).reshape(6, N)
            out1 = dP
            out2 = np.exp(P) * dQ
            dlam_th = 2 * (dV * W + V * dW + dX * Y + X * dY) / c
            vec = []
            for g, ws in ((out1, wts ** ((s + 1) / 2)), (out2, wts ** ((s + 1) / 2)), (dlam_th, wts ** (s / 2))):
                cf = np.fft.fft(g) / N * ws
                vec.append(np.concatenate([cf.real, cf.imag]))
            cols.append(np.concatenate(vec))
            labels.append(("P_t" if comp == 0 else "eQ_t") + ":" + name)
    G = np.array(cols).T
    U, S, VT = np.linalg.svd(G, full_matrices=False)
    worst = VT[-1]
    top = sorted(zip(np.abs(worst), labels), reverse=True)[:4]
    return {"eps": eps, "s": s, "modes": M, "sigma_min": float(S[-1]), "sigma_min_over_eps": float(S[-1] / eps) if eps else None,
            "sigma_max": float(S[0]), "weakest_direction_top_components": [[float(v), l] for v, l in top],
            "five_smallest": [float(x) for x in S[-5:]]}


if __name__ == "__main__":
    K = int(sys.argv[1])
    a = float(Fraction(sys.argv[2]))
    ph = float(Fraction(sys.argv[3]))
    eps_list = [float(Fraction(x)) for x in sys.argv[4].split(",")]
    N = int(sys.argv[5])
    M = int(sys.argv[6])
    t0 = time.time()
    out = {"K": K, "a": a, "P_h(a)": ph, "N": N, "background": [], "gain": []}
    for eps in eps_list:
        if eps > 0:
            out["background"].append(background_check(K, a, ph, eps, N))
        out["gain"].append(linearized_gain(K, a, ph, eps, N, M))
        print(json.dumps(out["gain"][-1]), file=sys.stderr)
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
