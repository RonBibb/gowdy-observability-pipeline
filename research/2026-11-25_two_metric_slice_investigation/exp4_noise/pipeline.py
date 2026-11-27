"""Nonlinear measurement-and-reconstruction pipeline (Experiment 4).

Measurement: samples on N_obs uniform points of P(c), Q(c), lambda(c) [and lambda(a)], each perturbed by
iid Gaussian noise of standard deviation sigma in orthonormal-frame units (the Q noise is sigma e^{-P}).
Only mean-zero parts of lambda are used. Noise is drawn once per seed as standard normals of shape
(4, N_obs) and scaled by sigma, so every arm, bandwidth and noise level sees the same realization.

Differentiation rule: the measured lambda samples are differentiated spectrally after projection onto
|k| <= K (band-limited trigonometric interpolant), lambda_theta,k = i k lambda_k. The least-squares row
weight is the inverse noise standard deviation of that derivative, 1/k (BLUE for this noise model).

Reconstruction: unknown = initial velocity in the polar frame of the background, Fourier modes |k| <= K
(zero mode of f_phi fixed to 0 by the momentum constraint). Chord (frozen-derivative Newton) iteration
  f_{n+1} = f_n + G_K [data - F(f_n)],
with F the nonlinear forward map (my pseudo-spectral solver) and G_K the per-mode least-squares inverse
of the background derivative. The first step from f_0 = 0 is the linearized (Born) inverse.
"""
import math

import numpy as np

from gowdy_core import (evolve, lambda_theta, modal_rows, modal_transfers, primitive,
                        theta_grid, whitened_matrices, d_theta)


def make_truth(n_sim, K_t, p, eps, seed):
    """Polar-frame velocity, modes 0..K_t, spectrum (1+k^2)^{-p/2}, L2 norm eps, zero mode of f_phi = 0."""
    rng = np.random.default_rng(seed)
    th = theta_grid(n_sim)
    f = np.zeros((2, n_sim))
    for k in range(K_t + 1):
        w = (1.0 + k * k) ** (-p / 2.0)
        a, b = rng.normal(size=2) * w, rng.normal(size=2) * w
        if k == 0:
            a[1] = 0.0
            f += a[:, None]
        else:
            f += a[:, None] * np.cos(k * th) + b[:, None] * np.sin(k * th)
    f *= eps / l2(f)
    return f


def l2(f):
    """L2 norm (1/2pi int |f|^2)^(1/2) of a grid function (exact for band-limited f)."""
    return float(np.sqrt(np.mean(np.sum(f * f, axis=0))))


class Forward:
    """Nonlinear forward map for a background given by Cauchy data on a uniform grid."""

    def __init__(self, bg, c, n_sim, n_obs, rtol=1e-12, atol=1e-15, with_mean=False):
        assert n_sim % n_obs == 0
        self.bg, self.c, self.n_sim, self.n_obs = bg, c, n_sim, n_obs
        self.with_mean = with_mean
        self.rtol, self.atol = rtol, atol
        th = theta_grid(n_sim)
        self.state_a, self.chi_a = bg.initial_state(th)
        self.stride = n_sim // n_obs
        back, _ = evolve(self.state_a.copy(), bg.a, c, rtol=rtol, atol=atol)
        self.back_c = back
        if hasattr(bg, "frame_angle_at"):
            self.chi_c_obs = bg.frame_angle_at(c, theta_grid(n_obs))
        else:
            self.chi_c_obs = np.zeros(n_obs)
        self.P_c_obs = back[0, ::self.stride]
        self.nfev = 0

    def coordinates_at_a(self, f_rot):
        ch = self.chi_a
        fP = np.cos(ch) * f_rot[0] - np.sin(ch) * f_rot[1]
        fQ = np.sin(ch) * f_rot[0] + np.cos(ch) * f_rot[1]
        return fP, np.exp(-self.state_a[0]) * fQ

    def __call__(self, f_rot):
        Pt, Qt = self.coordinates_at_a(f_rot)
        state = self.state_a.copy()
        state[1] += Pt
        state[3] += Qt
        lam_a = primitive(lambda_theta(state, self.bg.a), self.n_sim)
        if self.with_mean:
            from gowdy_core import evolve_with_mean
            term, mean_change, nfev = evolve_with_mean(state, self.bg.a, self.c, rtol=self.rtol, atol=self.atol)
        else:
            term, nfev = evolve(state, self.bg.a, self.c, rtol=self.rtol, atol=self.atol)
            mean_change = 0.0
        self.nfev += nfev
        lam_c = primitive(lambda_theta(term, self.c), self.n_sim) + mean_change
        s = self.stride
        return {"P": term[0, ::s], "Q": term[2, ::s], "lam_c": lam_c[::s], "lam_a": lam_a[::s],
                "spectral_tail": float(np.max(np.abs(np.fft.rfft(term[[0, 2]], axis=-1)
                                                      [:, self.n_sim // 3:])) / self.n_sim)}


def noisy(data, eta, sigma, P_true):
    return {"P": data["P"] + sigma * eta[0],
            "Q": data["Q"] + sigma * np.exp(-P_true) * eta[1],
            "lam_c": data["lam_c"] + sigma * eta[2],
            "lam_a": data["lam_a"] + sigma * eta[3]}


class LoopInverse:
    """Per-mode least-squares inverse of the background derivative, rotating frame, |k| <= K."""

    def __init__(self, bg, c, K, rtol=1e-12):
        self.bg, self.c, self.K = bg, c, K
        ks = np.arange(K + 1)
        Z, Zt, Rc, Rtc, _ = modal_transfers(bg, c, ks, rtol=rtol)
        _, lam_c, lam_a = modal_rows(bg, c, ks, Z, Zt, Rc, Rtc)
        self.rows = {"Z": Z, "lam_theta_c": lam_c, "lam_theta_a": lam_a}
        W = whitened_matrices(ks, Z, lam_c, lam_a)
        self.G = {}
        for arm, mats in W.items():
            G = np.zeros((K + 1, 2, mats.shape[1]), dtype=complex)
            G[0, 0, :2] = np.linalg.pinv(mats[0][:2, :1])[0]
            G[1:] = np.linalg.pinv(mats[1:])
            self.G[arm] = G

    def step(self, residual, arm, chi_c, P_c, n_obs, n_sim):
        K = self.K
        assert K <= n_obs // 2 - 1
        w0, w1 = residual["P"], np.exp(P_c) * residual["Q"]
        zR = np.cos(chi_c) * w0 + np.sin(chi_c) * w1
        zphi = -np.sin(chi_c) * w0 + np.cos(chi_c) * w1
        spec = np.fft.rfft(np.stack([zR, zphi, residual["lam_c"], residual["lam_a"]]),
                           axis=-1)[:, :K + 1] / n_obs
        ks = np.arange(K + 1)
        # Differentiate the measured potentials (band-limited spectral rule), then weight by 1/(ik).
        lam_theta = 1j * ks[None, :] * spec[2:]
        inv = np.zeros(K + 1, dtype=complex)
        inv[1:] = 1.0 / (1j * ks[1:])
        lam_rows = inv[None, :] * lam_theta
        data = np.concatenate([spec[:2], lam_rows], axis=0).T          # (K+1, 4)
        nrow = {"O": 2, "M1": 3, "M2": 4}[arm]
        coef = np.einsum("kij,kj->ki", self.G[arm], data[:, :nrow])      # (K+1, 2)
        full = np.zeros((2, n_sim // 2 + 1), dtype=complex)
        full[:, :K + 1] = coef.T * n_sim
        return np.fft.irfft(full, n=n_sim, axis=-1)


def chord(forward, inverse, data, arm, truth, max_iter=10, diverge=1e3, stall=0.3, tiny=1e-14, f_cap=1.0):
    """Frozen-derivative Newton iteration. Stops when the step stops contracting (solver floor reached),
    when it is below `tiny`, after max_iter steps, on divergence, or when the iterate leaves the regime of the
    background (velocity L2 norm > f_cap, about the background's own velocity scale k0 sinh R(a) = 1.3); the
    nonlinear solve is not attempted from such a state. No forward solve is needed to score the final iterate."""
    f = np.zeros((2, forward.n_sim))
    history = []
    prev = None
    for it in range(max_iter):
        if it > 0 and l2(f) > f_cap:
            history.append({"iteration": it, "velocity_error": l2(f - truth) if truth is not None else None,
                            "stopped": "out_of_range"})
            return f, history
        model = forward(f)
        residual = {key: data[key] - model[key] for key in ("P", "Q", "lam_c", "lam_a")}
        rnorm = float(np.sqrt(sum(np.mean(residual[k] ** 2) for k in ("P", "Q"))))
        rec = {"iteration": it, "orbit_residual_rms": rnorm,
               "velocity_error": l2(f - truth) if truth is not None else None}
        step = inverse.step(residual, arm, forward.chi_c_obs, forward.P_c_obs,
                            forward.n_obs, forward.n_sim)
        snorm = l2(step)
        rec["step_norm"] = snorm
        history.append(rec)
        if not np.isfinite(snorm) or snorm > diverge:
            history[-1]["stopped"] = "diverged"
            return f, history
        f = f + step
        if snorm < tiny or (prev is not None and it >= 2 and snorm > stall * prev):
            history.append({"iteration": it + 1, "velocity_error": l2(f - truth) if truth is not None else None,
                            "stopped": "floor" if snorm >= tiny else "converged"})
            return f, history
        prev = snorm
    history.append({"iteration": max_iter, "velocity_error": l2(f - truth) if truth is not None else None,
                    "stopped": "max_iter"})
    return f, history


class GenericInverse:
    """Band-limited least-squares inverse of the derivative at an arbitrary background (no frame reduction).

    Unknown: velocity in the orthonormal frame (e_P, e_Q) at a, real Fourier basis 1, cos k th, sin k th, k <= K, per
    component, restricted to the momentum-constraint subspace int <f, U_theta(a)> = 0. Data: Fourier coefficients
    k <= K_data of (dP, e^P dQ) at c and of lambda(c) [lambda(a)] on the observation grid, whitened as in the modal
    inverse (a lambda row is lambda_theta,k/(ik), i.e. the differentiated potential with inverse-noise weight).
    Jacobian columns come from the tangent-linear solver gowdy_core.tangent_evolve. Singular values `sv[arm]` are
    gains from the L2 velocity norm to whitened data; the expected squared error is (sigma^2/N_obs) sum 1/sv^2.
    """

    def __init__(self, bg, c, K, K_data, n_sim, n_obs, rtol=1e-12, atol=1e-13, with_mean=False, base_velocity=None,
                 row_P_c=None):
        from gowdy_core import tangent_evolve, tangent_lambda_theta
        assert n_sim % n_obs == 0 and K_data <= n_obs // 2 - 1
        self.K, self.K_data, self.n_sim, self.n_obs = K, K_data, n_sim, n_obs
        self.a, self.c = bg.a, c
        th = theta_grid(n_sim)
        state, chi = bg.initial_state(th)
        assert np.all(chi == 0.0)
        state = state.copy()
        if base_velocity is not None:
            state[1] += base_velocity[0]
            state[3] += np.exp(-state[0]) * base_velocity[1]
        P_a = state[0]
        basis = []
        for comp in (0, 1):
            for k in range(K + 1):
                for kind in (("cos",) if k == 0 else ("cos", "sin")):
                    f = np.zeros((2, n_sim))
                    f[comp] = np.cos(k * th) if kind == "cos" else np.sin(k * th)
                    basis.append(f)
        basis = np.array(basis)
        Px, Qx = d_theta(np.stack([state[0], state[2]]), n_sim)
        Utheta = np.stack([Px, np.exp(P_a) * Qx])
        cons = np.array([np.mean(np.sum(b * Utheta, axis=0)) for b in basis])
        Qm, _ = np.linalg.qr(np.concatenate([cons[:, None], np.eye(len(basis))], axis=1))
        null = Qm[:, 1:len(basis)]
        dirs = np.stack([basis[:, 0], np.exp(-P_a)[None, :] * basis[:, 1]], axis=1)
        if with_mean:
            back, tang, dmean = tangent_evolve(state, dirs, bg.a, c, rtol=rtol, atol=atol, with_mean=True)
        else:
            back, tang = tangent_evolve(state, dirs, bg.a, c, rtol=rtol, atol=atol)
            dmean = np.zeros(len(basis))
        s = n_sim // n_obs
        self.P_c = back[0, ::s] if row_P_c is None else row_P_c
        lam_c = primitive(tangent_lambda_theta(back, tang, c), n_sim)[:, ::s] + dmean[:, None]
        lam_a = np.stack([primitive(-2.0 * bg.a * np.sum(b * Utheta, axis=0), n_sim)[::s] for b in basis])
        rows = [self._coeffs(tang[:, 0, ::s]), self._coeffs(np.exp(self.P_c)[None, :] * tang[:, 2, ::s]),
                self._coeffs(lam_c), self._coeffs(lam_a)]
        B = basis.reshape(len(basis), -1)
        metric = null.T @ ((B @ B.T) / n_sim) @ null          # L2 Gram matrix on the constraint subspace
        to_unit = np.linalg.solve(np.linalg.cholesky(metric).T, np.eye(metric.shape[0]))
        self.basis = basis
        self.coef_map = null @ to_unit
        self.G, self.sv, self.An, self.energy_sv = {}, {}, {}, {}
        ks = np.concatenate([np.arange(K_data + 1), np.arange(1, K_data + 1)]).astype(float)
        sa = math.sqrt(c / bg.a)
        # Experiment 3 weights: orbit sqrt(c/a)<k>; lambda(c) row = lambda_theta/(ik) -> sqrt(c/a)/(2c) k (mean: sqrt(c/a)/(2c));
        # lambda(a) row -> k/(2a) (mean anchored, weight 0).
        wts = [sa * np.sqrt(1 + ks * ks), sa * np.sqrt(1 + ks * ks),
               np.where(ks == 0, sa / (2 * c), sa / (2 * c) * ks), ks / (2 * bg.a)]
        for arm, nf in (("O", 2), ("M1", 3), ("M2", 4)):
            An = np.concatenate(rows[:nf], axis=0) @ null @ to_unit
            U, sv, Vt = np.linalg.svd(An, full_matrices=False)
            self.sv[arm] = sv
            self.An[arm] = An
            self.G[arm] = (null @ to_unit @ (Vt.T / sv) @ U.T, nf)
            We = np.concatenate(wts[:nf])
            self.energy_sv[arm] = np.linalg.svd(We[:, None] * An, compute_uv=False)

    def _coeffs(self, values):
        """Whitened real Fourier rows k <= K_data: white sample noise sigma gives variance sigma^2/N_obs per row."""
        spec = np.fft.rfft(values, axis=-1)[:, :self.K_data + 1] / self.n_obs
        re = spec.real.copy()
        im = spec.imag[:, 1:].copy()
        re[:, 1:] *= math.sqrt(2.0)
        im *= math.sqrt(2.0)
        return np.concatenate([re, im], axis=1).T

    def amplification(self, arm):
        return float(math.sqrt(np.sum(1.0 / self.sv[arm] ** 2)))

    def whitened(self, residual, arm, P_c):
        nf = {"O": 2, "M1": 3, "M2": 4}[arm]
        fields = [residual["P"], np.exp(P_c) * residual["Q"], residual["lam_c"], residual["lam_a"]][:nf]
        return np.concatenate([self._coeffs(f[None, :])[:, 0] for f in fields])

    def expand(self, unit_coords):
        """Velocity field (2, n_sim) from L2-orthonormal coordinates on the constrained band."""
        return np.tensordot(self.coef_map @ unit_coords, self.basis, axes=(0, 0))

    def step(self, residual, arm, chi_c, P_c, n_obs, n_sim):
        G, nf = self.G[arm]
        fields = [residual["P"], np.exp(P_c) * residual["Q"], residual["lam_c"], residual["lam_a"]][:nf]
        data = np.concatenate([self._coeffs(f[None, :])[:, 0] for f in fields])
        return np.tensordot(G @ data, self.basis, axes=(0, 0))


def make_truth_frame(n_sim, K_t, p, eps, seed, Utheta_a):
    """Velocity in the (e_P, e_Q) frame, modes 0..K_t, spectrum (1+k^2)^{-p/2}, projected onto the momentum-constraint
    hyperplane int <f, U_theta(a)> = 0 (L2-orthogonal projection), L2 norm eps."""
    rng = np.random.default_rng(seed)
    th = theta_grid(n_sim)
    f = np.zeros((2, n_sim))
    for k in range(K_t + 1):
        w = (1.0 + k * k) ** (-p / 2.0)
        a_, b_ = rng.normal(size=2) * w, rng.normal(size=2) * w
        f += a_[:, None] * np.cos(k * th) + (b_[:, None] * np.sin(k * th) if k > 0 else 0.0)
    u = Utheta_a
    f = f - (np.mean(np.sum(f * u, axis=0)) / np.mean(np.sum(u * u, axis=0))) * u
    return f * (eps / l2(f))
