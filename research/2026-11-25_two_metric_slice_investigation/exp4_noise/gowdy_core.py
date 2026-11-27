"""Core numerics for Experiment 4 (noise robustness of two-slice velocity recovery).

Independent implementation (not imported from the manuscript drivers):
  * a background interface, with the circular-loop Gowdy solution in closed form;
  * a pseudo-spectral nonlinear Gowdy solver in the (P, Q) coordinates;
  * a generic tangent-linear (Jacobian) solver for any background given by Cauchy data;
  * per-Fourier-mode linearized transfers in the rotating polar frame of the circular loop.

Conventions (manuscript, finite_time_observability.tex lines 80-97): target metric dP^2 + e^{2P} dQ^2,
D_t U_t + U_t / t - D_theta U_theta = 0, lambda_theta = -2 t <U_t, U_theta>.
Velocity perturbations are written in the orthonormal frame e_P = d/dP, e_Q = e^{-P} d/dQ.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp

J = np.array([[0.0, -1.0], [1.0, 0.0]])


def theta_grid(n):
    return 2.0 * math.pi * np.arange(n) / n


def wavenumbers(n):
    k = np.arange(n // 2 + 1, dtype=float)
    first = 1j * k
    if n % 2 == 0:
        first[-1] = 0.0
    return k, first, -k * k


def d_theta(values, n):
    _, first, _ = wavenumbers(n)
    return np.fft.irfft(first * np.fft.rfft(values, axis=-1), n=n, axis=-1)


def primitive(values, n):
    """Mean-zero spectral primitive of a periodic function (its mean is dropped)."""
    k, _, _ = wavenumbers(n)
    spectrum = np.fft.rfft(values, axis=-1)
    out = np.zeros_like(spectrum)
    out[..., 1:] = spectrum[..., 1:] / (1j * k[1:])
    if n % 2 == 0:
        out[..., -1] = 0.0
    return np.fft.irfft(out, n=n, axis=-1)


class CircularLoop:
    """U(t, th) = exp_{U0}(R(t)[cos(k0 th) e_P + sin(k0 th) e_Q]), U0 = (P, Q) = (0, 0).

    With tau = tanh(R/2) the Cayley transform of the geodesic disc gives
      P = log[(1 + tau^2 + 2 tau cos(k0 th)) / (1 - tau^2)],
      Q = 2 tau sin(k0 th) / (1 + tau^2 + 2 tau cos(k0 th)).
    R solves R'' + R'/t + k0^2 sinh R cosh R = 0 (circular_loop_collision.tex eq. circular-ode).
    """

    name = "circular_loop"

    def __init__(self, a=1.6, k0=4, R0=0.32, Rt0=0.0):
        self.a, self.k0, self.R0, self.Rt0 = float(a), int(k0), float(R0), float(Rt0)

    def describe(self):
        return {"background": self.name, "a": self.a, "winding": self.k0,
                "initial_radius": self.R0, "initial_radial_velocity": self.Rt0}

    def radial(self, c, rtol=1e-13):
        k0 = self.k0

        def rhs(t, y):
            return [y[1], -y[1] / t - k0 * k0 * math.sinh(y[0]) * math.cosh(y[0])]

        sol = solve_ivp(rhs, (self.a, c), [self.R0, self.Rt0], method="DOP853",
                        rtol=rtol, atol=1e-16, dense_output=True)
        assert sol.success
        return sol.sol

    def connection_angle(self, c, rtol=1e-13):
        """psi = int_a^c k0 cosh R dt (single-ray rotation of the polar frame)."""
        k0 = self.k0

        def rhs(t, y):
            return [y[1], -y[1] / t - k0 * k0 * math.sinh(y[0]) * math.cosh(y[0]),
                    k0 * math.cosh(y[0])]

        sol = solve_ivp(rhs, (self.a, c), [self.R0, self.Rt0, 0.0], method="DOP853",
                        rtol=rtol, atol=1e-16)
        assert sol.success
        return float(sol.y[2, -1]), float(sol.y[0, -1]), float(sol.y[1, -1])

    def fields(self, R, Rt, theta):
        """P, P_t, Q, Q_t and the polar-frame angle chi (e_R = cos chi e_P + sin chi e_Q)."""
        tau = math.tanh(R / 2.0)
        tau_t = 0.5 * (1.0 - tau * tau) * Rt
        c, s = np.cos(self.k0 * theta), np.sin(self.k0 * theta)
        D = 1.0 + tau * tau + 2.0 * tau * c
        P = np.log(D / (1.0 - tau * tau))
        Q = 2.0 * tau * s / D
        P_tau = (2.0 * tau + 2.0 * c) / D + 2.0 * tau / (1.0 - tau * tau)
        Q_tau = 2.0 * s * (1.0 - tau * tau) / (D * D)
        eR_P = 0.5 * (1.0 - tau * tau) * P_tau
        eR_Q = 0.5 * (1.0 - tau * tau) * np.exp(P) * Q_tau
        chi = np.arctan2(eR_Q, eR_P)
        return P, P_tau * tau_t, Q, Q_tau * tau_t, chi, np.hypot(eR_P, eR_Q)

    def initial_state(self, theta):
        P, Pt, Q, Qt, chi, _ = self.fields(self.R0, self.Rt0, theta)
        return np.stack([P, Pt, Q, Qt]), chi

    def frame_angle_at(self, c, theta):
        Rc, Rtc = self.radial(c)(c)
        return self.fields(Rc, Rtc, theta)[4]


class CoordinateFrame:
    """Any background given by Cauchy data, with velocities in the orthonormal frame (e_P, e_Q) (frame angle 0).

    Wrapping CircularLoop in it gives the circular loop without its rotating-frame reduction."""

    def __init__(self, inner):
        self.inner = inner
        self.a = inner.a
        self.name = "coordinate_frame:" + getattr(inner, "name", "background")

    def describe(self):
        return {"frame": "e_P,e_Q", **self.inner.describe()}

    def initial_state(self, theta):
        state, chi = self.inner.initial_state(theta)
        return state, np.zeros_like(chi)


def gowdy_rhs_factory(n):
    k, first, second = wavenumbers(n)

    def rhs(t, flat):
        P, Pt, Q, Qt = flat.reshape(4, n)
        spec = np.fft.rfft(np.stack([P, Q]), axis=-1)
        Px, Qx = np.fft.irfft(first * spec, n=n, axis=-1)
        Pxx, Qxx = np.fft.irfft(second * spec, n=n, axis=-1)
        e2P = np.exp(2.0 * P)
        Ptt = -Pt / t + Pxx + e2P * (Qt * Qt - Qx * Qx)
        Qtt = -Qt / t + Qxx - 2.0 * (Pt * Qt - Px * Qx)
        return np.concatenate([Pt, Ptt, Qt, Qtt])

    return rhs


def evolve(state, a, c, rtol=1e-12, atol=1e-14):
    """Nonlinear Gowdy evolution of (P, P_t, Q, Q_t) on a uniform grid from a to c."""
    n = state.shape[-1]
    sol = solve_ivp(gowdy_rhs_factory(n), (a, c), state.ravel(), method="DOP853",
                    rtol=rtol, atol=atol, t_eval=[c])
    assert sol.success, sol.message
    return sol.y[:, -1].reshape(4, n), int(sol.nfev)


def evolve_with_mean(state, a, c, rtol=1e-12, atol=1e-14):
    """Nonlinear evolution plus Lambda(t) = mean lambda(t) - mean lambda(a),
    dLambda/dt = -t mean(P_t^2 + P_th^2 + e^{2P}(Q_t^2 + Q_th^2))  (common initial anchor of the mean)."""
    n = state.shape[-1]
    base = gowdy_rhs_factory(n)
    _, first, _ = wavenumbers(n)

    def rhs(t, flat):
        core = flat[:4 * n]
        P, Pt, Q, Qt = core.reshape(4, n)
        Px, Qx = np.fft.irfft(first * np.fft.rfft(np.stack([P, Q]), axis=-1), n=n, axis=-1)
        lam_t = -t * np.mean(Pt * Pt + Px * Px + np.exp(2.0 * P) * (Qt * Qt + Qx * Qx))
        return np.concatenate([base(t, core), [lam_t]])

    y0 = np.concatenate([state.ravel(), [0.0]])
    sol = solve_ivp(rhs, (a, c), y0, method="DOP853", rtol=rtol, atol=atol, t_eval=[c])
    assert sol.success, sol.message
    y = sol.y[:, -1]
    return y[:4 * n].reshape(4, n), float(y[4 * n]), int(sol.nfev)


def lambda_theta(state, t):
    P, Pt, Q, Qt = state
    n = state.shape[-1]
    Px, Qx = d_theta(np.stack([P, Q]), n)
    return -2.0 * t * (Pt * Px + np.exp(2.0 * P) * Qt * Qx)


def tangent_rhs_factory(n, m, with_mean=False):
    """Background (4, n) plus m tangent copies (m, 4, n) [plus m tangent means of lambda]."""
    k, first, second = wavenumbers(n)
    size = 4 * n

    def rhs(t, flat):
        P, Pt, Q, Qt = flat[:size].reshape(4, n)
        dP, dPt, dQ, dQt = np.moveaxis(flat[size:size + 4 * m * n].reshape(m, 4, n), 1, 0)
        spec = np.fft.rfft(np.stack([P, Q]), axis=-1)
        Px, Qx = np.fft.irfft(first * spec, n=n, axis=-1)
        Pxx, Qxx = np.fft.irfft(second * spec, n=n, axis=-1)
        dspec = np.fft.rfft(np.stack([dP, dQ]), axis=-1)
        dPx, dQx = np.fft.irfft(first * dspec, n=n, axis=-1)
        dPxx, dQxx = np.fft.irfft(second * dspec, n=n, axis=-1)
        e2P = np.exp(2.0 * P)
        Ptt = -Pt / t + Pxx + e2P * (Qt * Qt - Qx * Qx)
        Qtt = -Qt / t + Qxx - 2.0 * (Pt * Qt - Px * Qx)
        dPtt = (-dPt / t + dPxx + 2.0 * e2P * dP * (Qt * Qt - Qx * Qx)
                + 2.0 * e2P * (Qt * dQt - Qx * dQx))
        dQtt = -dQt / t + dQxx - 2.0 * (dPt * Qt + Pt * dQt - dPx * Qx - Px * dQx)
        back = np.concatenate([Pt, Ptt, Qt, Qtt])
        tang = np.stack([dPt, dPtt, dQt, dQtt], axis=1)
        if not with_mean:
            return np.concatenate([back, tang.ravel()])
        dlam = -t * np.mean(2.0 * Pt * dPt + 2.0 * Px * dPx
                            + 2.0 * dP * e2P * (Qt * Qt + Qx * Qx)
                            + 2.0 * e2P * (Qt * dQt + Qx * dQx), axis=-1)
        return np.concatenate([back, tang.ravel(), dlam])

    return rhs


def tangent_evolve(state, directions, a, c, rtol=1e-12, atol=1e-15, with_mean=False):
    """Integrate the background and the tangent-linear map for velocity directions (m, 2, n).

    directions[:, 0] is dP_t(a); directions[:, 1] is dQ_t(a) (coordinate components).
    Returns terminal background (4, n), terminal tangents (m, 4, n) [and tangent Lambda(c), (m,)].
    """
    n = state.shape[-1]
    m = directions.shape[0]
    tang = np.zeros((m, 4, n))
    tang[:, 1] = directions[:, 0]
    tang[:, 3] = directions[:, 1]
    parts = [state.ravel(), tang.ravel()] + ([np.zeros(m)] if with_mean else [])
    y0 = np.concatenate(parts)
    sol = solve_ivp(tangent_rhs_factory(n, m, with_mean), (a, c), y0, method="DOP853",
                    rtol=rtol, atol=atol, t_eval=[c])
    assert sol.success, sol.message
    y = sol.y[:, -1]
    back = y[:4 * n].reshape(4, n)
    tg = y[4 * n:4 * n + 4 * m * n].reshape(m, 4, n)
    if with_mean:
        return back, tg, y[4 * n + 4 * m * n:]
    return back, tg


def tangent_lambda_theta(back, tang, t):
    P, Pt, Q, Qt = back
    n = back.shape[-1]
    Px, Qx = d_theta(np.stack([P, Q]), n)
    dP, dPt, dQ, dQt = np.moveaxis(tang, 1, 0)
    dPx, dQx = np.moveaxis(d_theta(np.stack([dP, dQ], axis=1), n), 1, 0)
    e2P = np.exp(2.0 * P)
    return -2.0 * t * (dPt * Px + Pt * dPx + 2.0 * e2P * dP * Qt * Qx
                       + e2P * (dQt * Qx + Qt * dQx))


def modal_transfers(bg, c, ks, rtol=1e-12, atol_scale=1e-15, chunk=128):
    """Rotating-frame Jacobi transfers for integer modes ks (circular loop only).

    For each k, Z(c) and Z_t(c) are 2x2 complex: columns are the responses to the initial
    velocity e_R, e_phi; rows are the (R, phi) components. Derived independently (see NOTES):
      z_tt = -z_t/t - (k^2 + Omega^2) z + 2 i k Omega J z - diag((k0 sinh R)^2, -R_t^2) z,
      Omega = k0 cosh R.
    """
    ks = np.asarray(ks, dtype=float)
    k0 = bg.k0
    Z = np.empty((len(ks), 2, 2), dtype=complex)
    Zt = np.empty_like(Z)
    nfev = 0
    for start in range(0, len(ks), chunk):
        kk = ks[start:start + chunk]
        n = len(kk)

        def rhs(t, y):
            R, v = y[0].real, y[1].real
            z = y[2:2 + 4 * n].reshape(n, 2, 2)
            zt = y[2 + 4 * n:].reshape(n, 2, 2)
            om = k0 * math.cosh(R)
            pot = np.array([(k0 * math.sinh(R)) ** 2, -v * v])
            ztt = (-zt / t - (kk * kk + om * om)[:, None, None] * z
                   + 2j * om * kk[:, None, None] * (J @ z) - pot[None, :, None] * z)
            head = np.array([v, -v / t - k0 * k0 * math.sinh(R) * math.cosh(R)], dtype=complex)
            return np.concatenate([head, zt.ravel(), ztt.ravel()])

        y0 = np.zeros(2 + 8 * n, dtype=complex)
        y0[0], y0[1] = bg.R0, bg.Rt0
        y0[2 + 4 * n:] = np.tile(np.eye(2).ravel(), n)
        scale = 1.0 / np.maximum(1.0, kk)
        atol = np.concatenate([[atol_scale, atol_scale],
                               np.repeat(scale, 4) * atol_scale,
                               np.full(4 * n, atol_scale)])
        sol = solve_ivp(rhs, (bg.a, c), y0, method="DOP853", rtol=rtol, atol=atol, t_eval=[c])
        assert sol.success, sol.message
        y = sol.y[:, -1]
        nfev += int(sol.nfev)
        Z[start:start + n] = y[2:2 + 4 * n].reshape(n, 2, 2)
        Zt[start:start + n] = y[2 + 4 * n:].reshape(n, 2, 2)
        Rc, Rtc = y[0].real, y[1].real
    return Z, Zt, float(Rc), float(Rtc), nfev


def modal_rows(bg, c, ks, Z, Zt, Rc, Rtc):
    """Linearized readings per mode (unnormalized, per unit initial velocity).

    orbit: z(c) in the polar frame (2x2);
    lam_c: delta lambda_theta(c) = -2c[k0 sinh R z_t^phi + R_t(i k z^R - Omega z^phi)]  (1x2);
    lam_a: delta lambda_theta(a) = -2a k0 sinh R(a) f^phi                               (1x2).
    """
    ks = np.asarray(ks, dtype=float)
    k0 = bg.k0
    om = k0 * math.cosh(Rc)
    S = k0 * math.sinh(Rc)
    lam_c = -2.0 * c * (S * Zt[:, 1, :] + Rtc * (1j * ks[:, None] * Z[:, 0, :] - om * Z[:, 1, :]))
    lam_a = np.zeros_like(lam_c)
    lam_a[:, 1] = -2.0 * bg.a * k0 * math.sinh(bg.R0)
    return Z, lam_c, lam_a


ARMS = ("O", "M1", "M2")


def energy_matrices(bg, c, ks, Z, lam_c, lam_a):
    """Energy-normalized per-mode observation matrices (manuscript normalization:
    sqrt(c/a) sqrt(1+k^2) on the orbit, sqrt(c/a)/c on lambda_theta(c), 1/a on lambda_theta(a))."""
    ks = np.asarray(ks, dtype=float)
    w = math.sqrt(c / bg.a)
    orbit = (w * np.sqrt(1.0 + ks * ks))[:, None, None] * Z
    mc = (w / c) * lam_c[:, None, :]
    ma = (1.0 / bg.a) * lam_a[:, None, :]
    return {"O": orbit, "M1": np.concatenate([orbit, mc], axis=1),
            "M2": np.concatenate([orbit, mc, ma], axis=1)}


def whitened_matrices(ks, Z, lam_c, lam_a):
    """Rows with equal noise variance under white sample noise on P, e^P Q and lambda.

    A lambda reading enters as its Fourier coefficient lambda_k = lambda_theta,k / (i k):
    differentiating the noisy potential multiplies its noise by k, and the inverse-covariance
    weight 1/k on the differentiated row is the same as using lambda_k itself.
    Mode k = 0 has no lambda row (only mean-zero parts of lambda are used).
    """
    ks = np.asarray(ks, dtype=float)
    inv = np.zeros(len(ks), dtype=complex)
    inv[ks > 0] = 1.0 / (1j * ks[ks > 0])
    lc = (inv[:, None] * lam_c)[:, None, :]
    la = (inv[:, None] * lam_a)[:, None, :]
    return {"O": Z, "M1": np.concatenate([Z, lc], axis=1),
            "M2": np.concatenate([Z, lc, la], axis=1)}


def smallest_singular(mats):
    return np.linalg.svd(mats, compute_uv=False)[:, -1]
