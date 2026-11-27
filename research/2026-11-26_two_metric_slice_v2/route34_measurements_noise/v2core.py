"""Route 3-4 core numerics, written for v2 (independent of the v1 solvers).

Gowdy equations in areal time t, target metric dP^2 + e^{2P} dQ^2 (manuscript convention):
    P_tt + P_t/t - P_thth = e^{2P}(Q_t^2 - Q_th^2)
    Q_tt + Q_t/t - Q_thth = -2(P_t Q_t - P_th Q_th)
    lambda_t = -t(P_t^2 + P_th^2 + e^{2P}(Q_t^2 + Q_th^2)),   lambda_th = -2t(P_t P_th + e^{2P} Q_t Q_th).
The state carries Lambda(t) = mean lambda(t) - mean lambda(a) (common initial anchor).

Integrators: a fixed-step Gragg-Bulirsch-Stoer extrapolation (modified midpoint, step numbers 2, 4, ..., 2L, polynomial
extrapolation in h^2) written here, and scipy DOP853 for comparison. Spatial derivatives are spectral on a uniform grid.

Ernst node background (exact): seed phase w = eps u(t) cos(k0 th), u(a) = 0, a u'(a) = 1,
u(t) = (pi/2)[J0(k0 a) Y0(k0 t) - Y0(k0 a) J0(k0 t)];  F = cosh(s w) + (g/s) sinh(s w), s = hypot(g, q);
P = -P0 - log F - log t,  Q = C eps t u'(t) sin(k0 th)/k0,  C = q e^{P0}.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, y0, y1


def golden_delay(m):
    return math.pi / (m + (math.sqrt(5.0) - 1.0) / 2.0)


class ErnstV2:
    def __init__(self, a=1.6, k0=4, eps=0.12, P0=0.2, g=0.55, q=0.37):
        self.a, self.k0, self.eps, self.P0, self.g, self.q = float(a), int(k0), float(eps), float(P0), float(g), float(q)
        self.s = math.hypot(g, q)
        self.C = q * math.exp(P0)

    def seed(self, t):
        k, a = self.k0, self.a
        A, B = j0(k * a), y0(k * a)
        u = 0.5 * math.pi * (A * y0(k * t) - B * j0(k * t))
        ut = 0.5 * math.pi * k * (-A * y1(k * t) + B * j1(k * t))
        return u, ut

    def fields(self, t, th):
        u, ut = self.seed(t)
        k0, s, g, eps = self.k0, self.s, self.g, self.eps
        cs, sn = np.cos(k0 * th), np.sin(k0 * th)
        w, wt, wth = eps * u * cs, eps * ut * cs, -eps * k0 * u * sn
        F = np.cosh(s * w) + (g / s) * np.sinh(s * w)
        Pw = (s * np.sinh(s * w) + g * np.cosh(s * w)) / F
        P = -self.P0 - np.log(F) - math.log(t)
        Pt = -Pw * wt - 1.0 / t
        Pth = -Pw * wth
        Q = self.C * eps * t * ut * sn / k0
        Qt = self.C * t * wth
        Qth = self.C * t * wt
        return {"P": P, "Pt": Pt, "Pth": Pth, "Q": Q, "Qt": Qt, "Qth": Qth}

    def state(self, t, n):
        th = 2 * math.pi * np.arange(n) / n
        f = self.fields(t, th)
        return np.stack([f["P"], f["Pt"], f["Q"], f["Qt"]])


def theta(n):
    return 2 * math.pi * np.arange(n) / n


def ik_vec(n):
    k = np.fft.fftfreq(n, 1.0 / n)
    ik = 1j * k
    if n % 2 == 0:
        ik[n // 2] = 0.0
    return ik, -(k * k)


def dth(f):
    n = f.shape[-1]
    ik, _ = ik_vec(n)
    return np.real(np.fft.ifft(ik * np.fft.fft(f, axis=-1), axis=-1)) if np.isrealobj(f) else \
        np.fft.ifft(ik * np.fft.fft(f, axis=-1), axis=-1)


def primitive_mean_zero(f):
    """Mean-zero spectral primitive of a real periodic grid function."""
    n = f.shape[-1]
    k = np.fft.fftfreq(n, 1.0 / n)
    F = np.fft.fft(f, axis=-1)
    out = np.zeros_like(F)
    nz = k != 0
    if n % 2 == 0:
        nz &= (np.abs(k) != n // 2)
    out[..., nz] = F[..., nz] / (1j * k[nz])
    return np.real(np.fft.ifft(out, axis=-1))


def nonlinear_rhs(t, y, n):
    """y = [P, P_t, Q, Q_t] (4n) + [Lambda] (1)."""
    P, Pt, Q, Qt = y[:4 * n].reshape(4, n)
    ik, mk2 = ik_vec(n)
    S = np.fft.fft(np.stack([P, Q]), axis=-1)
    Pth, Qth = np.real(np.fft.ifft(ik * S, axis=-1))
    Pxx, Qxx = np.real(np.fft.ifft(mk2 * S, axis=-1))
    E = np.exp(2 * P)
    Ptt = -Pt / t + Pxx + E * (Qt * Qt - Qth * Qth)
    Qtt = -Qt / t + Qxx - 2 * (Pt * Qt - Pth * Qth)
    Lt = -t * np.mean(Pt * Pt + Pth * Pth + E * (Qt * Qt + Qth * Qth))
    return np.concatenate([Pt, Ptt, Qt, Qtt, [Lt]])


def gbs(f, t0, t1, y0, H, levels=8):
    """Fixed macro step GBS (modified midpoint, n_j = 2j, Aitken-Neville in h^2). Returns y(t1), number of f calls."""
    steps = max(1, int(math.ceil(abs(t1 - t0) / H - 1e-12)))
    Hs = (t1 - t0) / steps
    nseq = [2 * (j + 1) for j in range(levels)]
    y = np.array(y0, dtype=np.result_type(y0, np.float64))
    t = t0
    calls = 0
    for _ in range(steps):
        f0 = f(t, y)
        calls += 1
        T = []
        for j, nj in enumerate(nseq):
            h = Hs / nj
            z0, z1 = y, y + h * f0
            for m in range(1, nj):
                z0, z1 = z1, z0 + 2 * h * f(t + m * h, z1)
                calls += 1
            fz = f(t + Hs, z1)
            calls += 1
            row = [0.5 * (z0 + z1 + h * fz)]
            for kk in range(1, j + 1):
                ratio = (nj / nseq[j - kk]) ** 2
                row.append(row[kk - 1] + (row[kk - 1] - T[kk - 1]) / (ratio - 1))
            T = row
        y = T[-1]
        t = t0 + (_ + 1) * Hs
    return y, calls


def evolve_nonlinear(state_a, a, c, method="gbs", H=None, rtol=1e-12, atol=1e-13, levels=8):
    """Evolve (P, P_t, Q, Q_t) with Lambda from a to c; returns (state_c (4, n), Lambda_c, info)."""
    n = state_a.shape[-1]
    y0 = np.concatenate([state_a.ravel(), [0.0]])
    f = lambda t, y: nonlinear_rhs(t, y, n)
    if method == "gbs":
        H = H if H is not None else min(0.02, 0.5 / (n / 2))
        y, calls = gbs(f, a, c, y0, H, levels)
        info = {"method": "gbs", "H": H, "levels": levels, "calls": calls}
    else:
        sol = solve_ivp(f, (a, c), y0, method="DOP853", rtol=rtol, atol=atol, t_eval=[c])
        assert sol.success, sol.message
        y = sol.y[:, -1]
        info = {"method": "DOP853", "rtol": rtol, "atol": atol, "calls": int(sol.nfev)}
    return y[:4 * n].reshape(4, n), float(y[4 * n]), info


def lambda_theta(state, t):
    P, Pt, Q, Qt = state
    Pth, Qth = dth(np.stack([P, Q]))
    return -2 * t * (Pt * Pth + np.exp(2 * P) * Qt * Qth)


def observe(state_a, state_c, Lambda_c, a, c):
    """Observed quantities on the simulation grid: P(c), Q(c), lambda(c) = mean-zero primitive + Lambda(c), lambda(a)."""
    lam_c = primitive_mean_zero(lambda_theta(state_c, c)) + Lambda_c
    lam_a = primitive_mean_zero(lambda_theta(state_a, a))
    return {"P": state_c[0].copy(), "Q": state_c[2].copy(), "lam_c": lam_c, "lam_a": lam_a,
            "lam_theta_c": lambda_theta(state_c, c), "lam_theta_a": lambda_theta(state_a, a)}


def with_velocity(state_a, f):
    """Add a frame velocity f = (f_P, f_Q) at a: P_t += f_P, Q_t += e^{-P} f_Q."""
    s = state_a.copy()
    s[1] += f[0]
    s[3] += np.exp(-s[0]) * f[1]
    return s


def resample(field, n_new):
    """Spectral resampling of real periodic grid functions (band-limited interpolation / truncation)."""
    n = field.shape[-1]
    F = np.fft.rfft(field, axis=-1)
    m = n_new // 2 + 1
    G = np.zeros(field.shape[:-1] + (m,), dtype=complex)
    keep = min(m, F.shape[-1])
    G[..., :keep] = F[..., :keep]
    if n % 2 == 0 and keep == F.shape[-1] and n_new > n:
        G[..., n // 2] *= 0.5        # split the Nyquist mode of the coarse grid
    return np.fft.irfft(G, n=n_new, axis=-1) * (n_new / n)


# ---------------- linearized columns on a full grid with the exact background ----------------

def tangent_rhs_factory(bg, n, m, with_mean=True):
    th = theta(n)
    ik, mk2 = ik_vec(n)

    def rhs(t, y):
        Y = y[:4 * m * n].reshape(4, m, n)
        p, pt, q, qt = Y
        B = bg.fields(t, th)
        E = np.exp(2 * B["P"])
        Pt_, Pth, Qt_, Qth = B["Pt"], B["Pth"], B["Qt"], B["Qth"]
        Sp, Sq = np.fft.fft(p, axis=-1), np.fft.fft(q, axis=-1)
        pth, qth = np.fft.ifft(ik * Sp, axis=-1), np.fft.ifft(ik * Sq, axis=-1)
        pxx, qxx = np.fft.ifft(mk2 * Sp, axis=-1), np.fft.ifft(mk2 * Sq, axis=-1)
        ptt = -pt / t + pxx + 2 * E * p * (Qt_ * Qt_ - Qth * Qth) + 2 * E * (Qt_ * qt - Qth * qth)
        qtt = -qt / t + qxx - 2 * (pt * Qt_ + Pt_ * qt - pth * Qth - Pth * qth)
        out = [np.stack([pt, ptt, qt, qtt]).ravel()]
        if with_mean:
            dl = -t * np.mean(2 * Pt_ * pt + 2 * Pth * pth + 2 * E * p * (Qt_ * Qt_ + Qth * Qth)
                              + 2 * E * (Qt_ * qt + Qth * qth), axis=-1)
            out.append(dl)
        return np.concatenate(out)

    return rhs


def linearized_columns(bg, c, n, inputs, H=None, levels=8):
    """Unit Fourier velocity inputs [(comp, k)], comp in {'P','Q'}: f_X = e^{ik th}. Returns raw (unweighted) coefficient
    arrays over physical modes fftfreq(n): dP(c), e^{P(c)} dQ(c), dlambda_theta(c), dlambda_theta(a), and dLambda(c)."""
    th = theta(n)
    m = len(inputs)
    Y = np.zeros((4, m, n), dtype=complex)
    Pa = bg.fields(bg.a, th)["P"]
    for j, (comp, k) in enumerate(inputs):
        ph = np.exp(1j * k * th)
        if comp == "P":
            Y[1, j] = ph
        else:
            Y[3, j] = np.exp(-Pa) * ph
    y0 = np.concatenate([Y.ravel(), np.zeros(m, dtype=complex)])
    rhs = tangent_rhs_factory(bg, n, m, True)
    H = H if H is not None else min(0.02, 0.5 / (n / 2))
    y, calls = gbs(rhs, bg.a, c, y0, H, levels)
    p, pt, q, qt = y[:4 * m * n].reshape(4, m, n)
    dLam = y[4 * m * n:]
    B = bg.fields(c, th)
    E = np.exp(2 * B["P"])
    ik, _ = ik_vec(n)
    pth = np.fft.ifft(ik * np.fft.fft(p, axis=-1), axis=-1)
    qth = np.fft.ifft(ik * np.fft.fft(q, axis=-1), axis=-1)
    dlth_c = -2 * c * (pt * B["Pth"] + B["Pt"] * pth + 2 * p * E * B["Qt"] * B["Qth"] + E * (qt * B["Qth"] + B["Qt"] * qth))
    Ba = bg.fields(bg.a, th)
    fP, fQ = Y[1], np.exp(Ba["P"]) * Y[3]
    dlth_a = -2 * bg.a * (fP * Ba["Pth"] + fQ * np.exp(Ba["P"]) * Ba["Qth"])
    co = lambda x: np.fft.fft(x, axis=-1) / n
    return {"OP": co(p), "OQ": co(np.exp(B["P"]) * q), "Rc_raw": co(dlth_c), "Ra_raw": co(dlth_a), "Lam_raw": dLam,
            "k": np.fft.fftfreq(n, 1.0 / n).round().astype(int), "calls": calls, "H": H}
