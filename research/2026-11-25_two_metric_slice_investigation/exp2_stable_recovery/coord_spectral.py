"""Float64 linearized circular-loop observation in the coordinates (P,Q), without the polar-frame reduction.

The background is written in closed form in the upper half-plane z = Q + i e^{-P}:
  U(t,theta) = M_beta(i e^{R(t)}),  beta = k0 theta - pi,
  M_beta(w) = (cos(beta/2) w + sin(beta/2)) / (-sin(beta/2) w + cos(beta/2))  (rotation about i by beta),
which is exp_i(R n(theta)) with n = cos(k0 th) e_P + sin(k0 th) e_Q.  The linearized Gowdy equations are the
coordinate linearization of the wave map (checked against sympy in this file), integrated pseudo-spectrally in
theta.  Inputs and outputs are converted to the polar frame only at t=a and t=c, pointwise, so the mode
decoupling and the observation formulas are tested rather than assumed.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp


def radial_solution(a, c, k0, R0, Rt0=0.0, rtol=1e-13):
    def rhs(t, y):
        return [y[1], -y[1] / t - k0 * k0 * math.sinh(y[0]) * math.cosh(y[0])]
    sol = solve_ivp(rhs, (a, c), [R0, Rt0], method="DOP853", rtol=rtol, atol=1e-15, dense_output=True)
    assert sol.success
    return sol.sol


def background_fields(t, theta, k0, R, Rt):
    """P, Q and first derivatives on the grid; also the Euclidean angle psi of e_R and y = Im z."""
    beta = k0 * theta - math.pi
    cb, sb = np.cos(beta / 2), np.sin(beta / 2)
    w = 1j * math.exp(R)
    den = -sb * w + cb
    z = (cb * w + sb) / den
    dM = 1.0 / den**2                      # M_beta'(w)
    z_R = dM * w                            # d/dR M_beta(i e^R) = M' * i e^R
    z_t = Rt * z_R
    z_th = k0 * (1 + z * z) / 2             # generator of rotations about i
    yv = z.imag
    P = -np.log(yv)
    Q = z.real
    P_t, P_th = -z_t.imag / yv, -z_th.imag / yv
    Q_t, Q_th = z_t.real, z_th.real
    psi = np.angle(z_R)                     # Euclidean direction of e_R (unit tangent of r -> M(i e^r))
    return {"P": P, "Q": Q, "P_t": P_t, "P_th": P_th, "Q_t": Q_t, "Q_th": Q_th, "psi": psi, "y": yv,
            "z": z, "z_R": z_R, "dM": dM, "den": den, "sb": sb}


def background_residual(t, theta, k0, R, Rt):
    """Residual of the two coordinate Gowdy equations for the closed-form background (analytic derivatives)."""
    b = background_fields(t, theta, k0, R, Rt)
    Rtt = -Rt / t - k0 * k0 * math.sinh(R) * math.cosh(R)
    w = 1j * math.exp(R)
    d2M = 2 * b["sb"] / b["den"] ** 3
    z_RR = d2M * w * w + b["dM"] * w
    z_tt = z_RR * Rt * Rt + b["z_R"] * Rtt
    z = b["z"]
    z_thth = k0 * k0 * z * (1 + z * z) / 2
    yv = b["y"]
    z_t = Rt * b["z_R"]
    z_th = k0 * (1 + z * z) / 2
    P_tt = -z_tt.imag / yv + (z_t.imag / yv) ** 2
    P_thth = -z_thth.imag / yv + (z_th.imag / yv) ** 2
    Q_tt, Q_thth = z_tt.real, z_thth.real
    e2P = np.exp(2 * b["P"])
    resP = P_tt + b["P_t"] / t - P_thth - e2P * (b["Q_t"] ** 2 - b["Q_th"] ** 2)
    resQ = Q_tt + b["Q_t"] / t - Q_thth + 2 * (b["P_t"] * b["Q_t"] - b["P_th"] * b["Q_th"])
    return float(np.max(np.abs(resP))), float(np.max(np.abs(resQ)))


def linear_rhs_terms(b, dP, dQ, dPt, dQt, dPth, dQth, dPthth, dQthth, t):
    """Coordinate linearization of P_tt + P_t/t - P_thth - e^{2P}(Q_t^2-Q_th^2) = 0 and
    Q_tt + Q_t/t - Q_thth + 2(P_tQ_t - P_thQ_th) = 0."""
    e2P = np.exp(2 * b["P"])
    aP = (-dPt / t + dPthth + 2 * e2P * (b["Q_t"] ** 2 - b["Q_th"] ** 2) * dP
          + 2 * e2P * (b["Q_t"] * dQt - b["Q_th"] * dQth))
    aQ = (-dQt / t + dQthth
          - 2 * (b["Q_t"] * dPt + b["P_t"] * dQt - b["Q_th"] * dPth - b["P_th"] * dQth))
    return aP, aQ


def sympy_check_linearization(seed=1):
    """Compare linear_rhs_terms with sympy's linearization of the wave map at random values."""
    import sympy as sp
    rng = np.random.default_rng(seed)
    syms = sp.symbols("P Q Pt Pth Qt Qth dP dQ dPt dQt dPth dQth dPthth dQthth t eps")
    P, Q, Pt, Pth, Qt, Qth, dP, dQ, dPt, dQt, dPth, dQth, dPthth, dQthth, t, eps = syms
    # second time derivatives from the wave map, as functions of first derivatives and P_thth etc.
    Pthth, Qthth = sp.symbols("Pthth Qthth")
    Ptt = -Pt / t + Pthth + sp.exp(2 * P) * (Qt**2 - Qth**2)
    Qtt = -Qt / t + Qthth - 2 * (Pt * Qt - Pth * Qth)
    sub = {P: P + eps * dP, Q: Q + eps * dQ, Pt: Pt + eps * dPt, Qt: Qt + eps * dQt,
           Pth: Pth + eps * dPth, Qth: Qth + eps * dQth, Pthth: Pthth + eps * dPthth,
           Qthth: Qthth + eps * dQthth}
    lin = [sp.diff(e.subs(sub, simultaneous=True), eps).subs(eps, 0) for e in (Ptt, Qtt)]
    worst = 0.0
    for _ in range(20):
        vals = {s: float(rng.normal()) for s in (P, Q, Pt, Pth, Qt, Qth, dP, dQ, dPt, dQt, dPth, dQth,
                                                   dPthth, dQthth, Pthth, Qthth)}
        vals[t] = float(rng.uniform(0.5, 3))
        b = {"P": vals[P], "P_t": vals[Pt], "P_th": vals[Pth], "Q_t": vals[Qt], "Q_th": vals[Qth]}
        aP, aQ = linear_rhs_terms(b, vals[dP], vals[dQ], vals[dPt], vals[dQt], vals[dPth], vals[dQth],
                                  vals[dPthth], vals[dQthth], vals[t])
        sP, sQ = (float(e.subs(vals)) for e in lin)
        worst = max(worst, abs(aP - sP), abs(aQ - sQ))
    return worst


def frame_vectors(b):
    """Coordinate components (dP,dQ) of e_R and e_Phi = J e_R (J: +90 degrees in (Q, y))."""
    psi, yv = b["psi"], b["y"]
    eR = (-np.sin(psi), yv * np.cos(psi))
    eF = (-np.cos(psi), -yv * np.sin(psi))
    return eR, eF


def inner(b, V, Wv):
    return V[0] * Wv[0] + np.exp(2 * b["P"]) * V[1] * Wv[1]


def observe_mode(a, d, k, k0, R0, Rt0=0.0, N=4096, rtol=1e-12, bg_rtol=1e-13):
    """Return the normalized 3x2 matrix (orbit e_R, orbit e_Phi, metric gradient) for rotating mode k,
    leakage diagnostics and the initial-slice metric row."""
    c = a + d
    rad = radial_solution(a, c, k0, R0, Rt0, rtol=bg_rtol)
    theta = 2 * np.pi * np.arange(N) / N
    m = np.fft.fftfreq(N, 1.0 / N)
    ik = 1j * m
    ik[N // 2] = 0.0
    k2 = -(m**2)
    carrier = np.exp(1j * k * theta)

    def bg(t):
        R, Rt = rad(t)
        return background_fields(t, theta, k0, R, Rt)

    b0 = bg(a)
    eR0, eF0 = frame_vectors(b0)
    # columns: unit initial velocity along e_R, along e_Phi, times e^{ik theta}
    init = []
    for col in range(2):
        e = eR0 if col == 0 else eF0
        init.append((np.zeros(N, complex), np.zeros(N, complex), e[0] * carrier, e[1] * carrier))
    y0 = np.concatenate([np.concatenate(x) for x in init])

    def dth(u):
        return np.fft.ifft(ik * np.fft.fft(u))

    def dthth(u):
        return np.fft.ifft(k2 * np.fft.fft(u))

    def rhs(t, y):
        b = bg(t)
        out = np.empty_like(y)
        for col in range(2):
            base = 4 * N * col
            dP, dQ, dPt, dQt = (y[base + j * N: base + (j + 1) * N] for j in range(4))
            aP, aQ = linear_rhs_terms(b, dP, dQ, dPt, dQt, dth(dP), dth(dQ), dthth(dP), dthth(dQ), t)
            out[base:base + N] = dPt
            out[base + N:base + 2 * N] = dQt
            out[base + 2 * N:base + 3 * N] = aP
            out[base + 3 * N:base + 4 * N] = aQ
        return out

    sol = solve_ivp(rhs, (a, c), y0, method="DOP853", rtol=rtol, atol=rtol * 1e-3, t_eval=[c])
    assert sol.success
    yc = sol.y[:, -1]
    bc = bg(c)
    eRc, eFc = frame_vectors(bc)
    nw = math.sqrt(c / a)
    M = np.zeros((3, 2), complex)
    leak = 0.0
    for col in range(2):
        base = 4 * N * col
        dP, dQ, dPt, dQt = (yc[base + j * N: base + (j + 1) * N] for j in range(4))
        zR = inner(bc, (dP, dQ), eRc)
        zF = inner(bc, (dP, dQ), eFc)
        e2P = np.exp(2 * bc["P"])
        dlam = -2 * c * (dPt * bc["P_th"] + bc["P_t"] * dth(dP) + 2 * e2P * dP * bc["Q_t"] * bc["Q_th"]
                         + e2P * (dQt * bc["Q_th"] + bc["Q_t"] * dth(dQ)))
        for row, field in enumerate((zR, zF, dlam)):
            coeff = np.mean(field * np.conj(carrier))
            resid = field - coeff * carrier
            scale = max(abs(coeff), 1e-300)
            leak = max(leak, float(np.sqrt(np.mean(np.abs(resid) ** 2)) / scale))
            weight = nw * math.sqrt(1 + k * k) if row < 2 else nw / c
            M[row, col] = weight * coeff
    R_c, Rt_c = rad(c)
    return {"matrix": M, "leakage_relative": leak, "R_c": float(R_c), "Rt_c": float(Rt_c),
            "steps": int(sol.t.size), "nfev": int(sol.nfev)}


def singular_values(M):
    s = np.linalg.svd(M, compute_uv=False)
    return [float(v) for v in s]
