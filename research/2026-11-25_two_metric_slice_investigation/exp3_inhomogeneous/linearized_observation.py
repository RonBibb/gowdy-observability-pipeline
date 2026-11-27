"""Exact linearized two-full-metric observation map on the Ernst node background.

Coordinates (P, Q); target metric dP^2 + e^{2P} dQ^2.  Gowdy equations
    P_tt + P_t/t - P_thth = e^{2P}(Q_t^2 - Q_th^2)
    Q_tt + Q_t/t - Q_thth = -2(P_t Q_t - P_th Q_th)
Linearization (p, q):
    p_tt + p_t/t - p_thth = 2e^{2P}[(Q_t^2-Q_th^2) p + Q_t q_t - Q_th q_th]
    q_tt + q_t/t - q_thth = -2[Q_t p_t + P_t q_t - Q_th p_th - P_th q_th]
Metric (positive-lambda_tau convention):
    lam_th = -2t(P_t P_th + e^{2P} Q_t Q_th),  lam_t = -t(P_t^2+P_th^2+e^{2P}(Q_t^2+Q_th^2)).

Bloch form: the background has period 2pi/k0, so a field is e^{i kappa th} phi(th)
with phi of period 2pi/k0, sampled on n points of [0, 2pi/k0).  Physical
wavenumbers are k = kappa + k0*m.

Unknown: f = (f_P, f_Q) = D_tV(a) in the frame (e_P, e_Q=e^{-P}d_Q); V(a)=0.
Observation channels (energy weights, Sobolev index s):
    O_P, O_Q : sqrt(c/a) (dP, e^P dQ)(c)            weight <k>^{s+1}
    R_c      : sqrt(c/a) dlam_th(c) / (2c)          weight <k>^s
    Lam      : sqrt(c/a) d(mean lam(c)) / (2c)       (common initial anchor)
    R_a      : dlam_th(a) / (2a) = -<f, U_th(a)>     weight <k>^s
"""
import math

import numpy as np
from scipy.integrate import solve_ivp


class BlochGrid:
    def __init__(self, k0, n, kappa, dtype=np.float64):
        self.k0, self.n, self.kappa = int(k0), int(n), int(kappa)
        real = dtype
        pi = np.pi if real is np.float64 else _pi_ld()
        self.theta = (2 * pi * np.arange(n, dtype=real)) / (k0 * n)
        self.m = np.fft.fftfreq(n, 1.0 / n).round().astype(np.int64)
        self.k = self.kappa + self.k0 * self.m
        cdt = np.complex128 if real is np.float64 else np.clongdouble
        self.ik = (1j * self.k).astype(cdt)
        self.k2 = (self.k.astype(real) ** 2).astype(real)
        zero = np.nonzero(self.k == 0)[0]
        self.zero_index = int(zero[0]) if len(zero) else None

    def index_of(self, k):
        hit = np.nonzero(self.k == k)[0]
        if not len(hit):
            raise ValueError(f"mode {k} not on grid")
        return int(hit[0])


def _pi_ld():
    import mpmath as mp
    with mp.workdps(40):
        return np.longdouble(mp.nstr(mp.pi, 40))


def input_modes(k0, kappa, kmax, kmin=0):
    """Physical modes k = kappa + k0*m with kmin <= |k| <= kmax."""
    m_lo = math.floor((-kmax - kappa) / k0) - 1
    m_hi = math.ceil((kmax - kappa) / k0) + 1
    ks = [kappa + k0 * m for m in range(m_lo, m_hi + 1)]
    return np.array(sorted([k for k in ks if kmin <= abs(k) <= kmax], key=lambda x: (abs(x), x)),
                    dtype=np.int64)


def make_rhs(bg, grid, batch, with_lambda):
    n = grid.n
    ik, k2 = grid.ik, grid.k2
    fft, ifft = np.fft.fft, np.fft.ifft

    def rhs(t, y):
        Y = y[: 4 * batch * n].reshape(4, batch, n)
        p, pt, q, qt = Y
        B = bg.fields(t, grid.theta)
        ph, qh = fft(p, axis=-1), fft(q, axis=-1)
        p_th, q_th = ifft(ik * ph, axis=-1), ifft(ik * qh, axis=-1)
        p_tt_space, q_tt_space = ifft(-k2 * ph, axis=-1), ifft(-k2 * qh, axis=-1)
        Qt, Qth, Pt, Pth, e2P = B["Qt"], B["Qth"], B["Pt"], B["Pth"], B["e2P"]
        dpt = p_tt_space - pt / t + 2 * e2P * ((Qt * Qt - Qth * Qth) * p + Qt * qt - Qth * q_th)
        dqt = q_tt_space - qt / t - 2 * (Qt * pt + Pt * qt - Qth * p_th - Pth * q_th)
        out = np.empty_like(y)
        out[: 4 * batch * n] = np.stack([pt, dpt, qt, dqt]).ravel()
        if with_lambda:
            dlam_t = -t * (2 * Pt * pt + 2 * Pth * p_th + 2 * p * e2P * (Qt * Qt + Qth * Qth)
                           + 2 * e2P * (Qt * qt + Qth * q_th))
            coef = fft(dlam_t, axis=-1)[:, grid.zero_index] / n
            out[4 * batch * n:] = coef
        return out

    return rhs


def initial_state(bg, grid, ks, components):
    """Columns: unit Fourier velocity inputs e^{ik th} e_X, X in components ('P','Q')."""
    n = grid.n
    batch = len(ks) * len(components)
    Y = np.zeros((4, batch, n), dtype=np.complex128)
    fa = bg.fields(bg.a, grid.theta)
    eminusP = np.exp(-fa["P"])
    labels = []
    col = 0
    for comp in components:
        for k in ks:
            m_index = grid.index_of(k)
            m = grid.m[m_index]
            phase = np.exp(1j * grid.k0 * m * grid.theta)
            if comp == "P":
                Y[1, col] = phase
            else:
                Y[3, col] = eminusP * phase
            labels.append((comp, int(k)))
            col += 1
    return Y, labels


def evolve(bg, grid, ks, components, delay, rtol, atol_factor=1e-2):
    Y0, labels = initial_state(bg, grid, ks, components)
    batch = Y0.shape[1]
    with_lambda = grid.zero_index is not None
    y0 = Y0.ravel()
    if with_lambda:
        y0 = np.concatenate([y0, np.zeros(batch, dtype=np.complex128)])
    rhs = make_rhs(bg, grid, batch, with_lambda)
    sol = solve_ivp(rhs, (bg.a, bg.a + delay), y0, method="DOP853", rtol=rtol,
                    atol=atol_factor * rtol, t_eval=[bg.a + delay])
    if not sol.success:
        raise RuntimeError(sol.message)
    yT = sol.y[:, -1]
    YT = yT[: 4 * batch * grid.n].reshape(4, batch, grid.n)
    lam = yT[4 * batch * grid.n:] if with_lambda else np.zeros(batch, dtype=np.complex128)
    return Y0, YT, lam, labels, {"nfev": int(sol.nfev), "steps_estimate": int(sol.nfev // 12)}


def observation_columns(bg, grid, Y0, YT, lam, delay, s=0):
    """Weighted complex Fourier coefficients of every channel, per input column.

    Returns dict channel -> array (batch, n) indexed like grid.k, and 'Lam' -> (batch,).
    Columns are normalized to unit H^s velocity norm.
    """
    a, c = bg.a, bg.a + delay
    n = grid.n
    fft, ifft = np.fft.fft, np.fft.ifft
    kw = np.sqrt(1.0 + grid.k.astype(float) ** 2)
    Bc = bg.fields(c, grid.theta)
    Ba = bg.fields(a, grid.theta)
    p, pt, q, qt = YT
    q_th = ifft(grid.ik * fft(q, axis=-1), axis=-1)
    p_th = ifft(grid.ik * fft(p, axis=-1), axis=-1)
    lam_th_c = -2 * c * (pt * Bc["Pth"] + Bc["Pt"] * p_th + 2 * p * Bc["e2P"] * Bc["Qt"] * Bc["Qth"]
                         + Bc["e2P"] * (qt * Bc["Qth"] + Bc["Qt"] * q_th))
    scale = math.sqrt(c / a)
    OP = fft(p, axis=-1) / n
    OQ = fft(np.exp(Bc["P"]) * q, axis=-1) / n
    Rc = fft(lam_th_c, axis=-1) / n
    # initial metric reading, exact: -<f, U_th(a)>, f_P = p_t(a), f_Q = e^{P(a)} q_t(a)
    fP, fQ = Y0[1], np.exp(Ba["P"]) * Y0[3]
    Ra_grid = -(fP * Ba["Pth"] + fQ * np.exp(Ba["P"]) * Ba["Qth"])
    Ra = fft(Ra_grid, axis=-1) / n
    # input norms
    fPh, fQh = fft(fP, axis=-1) / n, fft(fQ, axis=-1) / n
    in_norm = np.sqrt(np.sum((np.abs(fPh) ** 2 + np.abs(fQh) ** 2) * kw ** (2 * s), axis=-1))
    cols = {
        "OP": scale * kw ** (s + 1) * OP / in_norm[:, None],
        "OQ": scale * kw ** (s + 1) * OQ / in_norm[:, None],
        "Rc": scale / (2 * c) * kw ** s * Rc / in_norm[:, None],
        "Ra": kw ** s * Ra / in_norm[:, None],
        "Lam": scale / (2 * c) * lam / in_norm,
    }
    return cols


CHANNEL_SETS = {
    "two_full_metrics": ("OP", "OQ", "Rc", "Lam", "Ra"),
    "terminal_metric_initial_orbit": ("OP", "OQ", "Rc", "Lam"),
    "orbit_only": ("OP", "OQ"),
    "orbit_plus_initial_metric": ("OP", "OQ", "Ra"),
}


def assemble(cols, channel_set):
    blocks = []
    for name in CHANNEL_SETS[channel_set]:
        block = cols[name]
        if block.ndim == 1:
            block = block[:, None]
        blocks.append(block)
    return np.concatenate(blocks, axis=1).T  # rows: outputs, columns: inputs
