"""Configuration-aware whitened Jacobian for the Ernst-node noise and replay experiments (routes 3.2, 4).

Same construction as v1 pipeline.GenericInverse (dense tangent-linear Jacobian on a uniform grid, velocity in the frame
(e_P, e_Q), real Fourier basis |k| <= K, momentum-constraint subspace, L2-orthonormal coordinates), but every measured
quantity keeps its own whitened row block, so a configuration is an explicit list of blocks:

  P        : real Fourier rows k = 0..K_data of dP(c)                      (2 K_data + 1 rows)
  eQ       : same rows of e^{P_bg(c)} dQ(c), the transverse orbit channel in the background frame
  lam_c_grad : rows k = 1..K_data of dlambda(c), i.e. dlambda_theta(c,k)/(ik) (2 K_data rows; mean-zero part)
  lam_c_mean : the k = 0 row of dlambda(c): dLambda(c), with the common anchor at a     (1 row)
  lam_a_grad : rows k = 1..K_data of dlambda(a) (2 K_data rows); its mean is the anchor and is not a row

Whitening: white sample noise of standard deviation sigma on P(c), e^{P_bg(c)} Q(c), lambda(c), lambda(a) samples gives
each row variance sigma^2 / N_obs (rows are sqrt(2)-scaled real/imaginary Fourier coefficients).
"""
import math
import os
import sys

import numpy as np

V1_EXP4 = os.environ.get("V1_EXP4", "/media/psf/line-e-boundary-state-paper/research/"
                         "2026-11-25_two_metric_slice_investigation/exp4_noise")
if V1_EXP4 not in sys.path:
    sys.path.insert(0, V1_EXP4)

from gowdy_core import d_theta, primitive, tangent_evolve, tangent_lambda_theta, theta_grid  # noqa: E402

CONFIG_BLOCKS = {"O": ("P", "eQ"), "A": ("P", "eQ", "lam_c_grad"), "B": ("P", "eQ", "lam_c_mean"),
                 "C": ("P", "eQ", "lam_c_grad", "lam_c_mean"),
                 "D": ("P", "eQ", "lam_c_grad", "lam_c_mean", "lam_a_grad")}


class ConfigJacobian:
    def __init__(self, bg, c, K, K_data, n_sim, n_obs, rtol=1e-12, atol=1e-13, base_velocity=None, row_P_c=None):
        assert n_sim % n_obs == 0 and K_data <= n_obs // 2 - 1
        self.bg, self.c, self.K, self.K_data, self.n_sim, self.n_obs = bg, c, K, K_data, n_sim, n_obs
        th = theta_grid(n_sim)
        state, _ = bg.initial_state(th)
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
        back, tang, dmean = tangent_evolve(state, dirs, bg.a, c, rtol=rtol, atol=atol, with_mean=True)
        s = n_sim // n_obs
        self.P_c = back[0, ::s] if row_P_c is None else row_P_c
        lam_c = primitive(tangent_lambda_theta(back, tang, c), n_sim)[:, ::s] + dmean[:, None]
        lam_a = np.stack([primitive(-2.0 * bg.a * np.sum(b * Utheta, axis=0), n_sim)[::s] for b in basis])
        raw = {"P": self.coeffs(tang[:, 0, ::s]), "eQ": self.coeffs(np.exp(self.P_c)[None, :] * tang[:, 2, ::s]),
               "lam_c": self.coeffs(lam_c), "lam_a": self.coeffs(lam_a)}
        B = basis.reshape(len(basis), -1)
        metric = null.T @ ((B @ B.T) / n_sim) @ null
        to_unit = np.linalg.solve(np.linalg.cholesky(metric).T, np.eye(metric.shape[0]))
        self.basis, self.null, self.to_unit = basis, null, to_unit
        self.coef_map = null @ to_unit
        blocks = self.split(raw)
        self.blocks = {name: M @ self.coef_map for name, M in blocks.items()}
        self.lam_a_mean_row_max = float(np.max(np.abs(raw["lam_a"][0])))
        self.n_unknowns = self.coef_map.shape[1]
        self.ks_rows = np.concatenate([np.arange(K_data + 1), np.arange(1, K_data + 1)]).astype(float)

    def coeffs(self, values):
        spec = np.fft.rfft(values, axis=-1)[:, :self.K_data + 1] / self.n_obs
        re = spec.real.copy()
        im = spec.imag[:, 1:].copy()
        re[:, 1:] *= math.sqrt(2.0)
        im *= math.sqrt(2.0)
        return np.concatenate([re, im], axis=1).T

    def split(self, raw):
        """Row blocks from full coefficient stacks (rows: re k=0..Kd, im k=1..Kd)."""
        return {"P": raw["P"], "eQ": raw["eQ"], "lam_c_grad": raw["lam_c"][1:], "lam_c_mean": raw["lam_c"][:1],
                "lam_a_grad": raw["lam_a"][1:]}

    def residual_blocks(self, residual):
        """Whitened residual blocks from grid residuals on the observation grid (keys P, Q, lam_c, lam_a)."""
        raw = {"P": self.coeffs(residual["P"][None, :])[:, 0],
               "eQ": self.coeffs((np.exp(self.P_c) * residual["Q"])[None, :])[:, 0],
               "lam_c": self.coeffs(residual["lam_c"][None, :])[:, 0],
               "lam_a": self.coeffs(residual["lam_a"][None, :])[:, 0]}
        return {"P": raw["P"], "eQ": raw["eQ"], "lam_c_grad": raw["lam_c"][1:], "lam_c_mean": raw["lam_c"][:1],
                "lam_a_grad": raw["lam_a"][1:]}

    def matrix(self, config):
        return np.concatenate([self.blocks[b] for b in CONFIG_BLOCKS[config]], axis=0)

    def vector(self, blocks, config):
        return np.concatenate([blocks[b] for b in CONFIG_BLOCKS[config]])

    def expand(self, unit_coords):
        return np.tensordot(self.coef_map @ unit_coords, self.basis, axes=(0, 0))

    def coords(self, f):
        """L2-orthonormal coordinates of a band-limited constrained velocity field f (2, n_sim) (least squares)."""
        B = self.basis.reshape(len(self.basis), -1)
        Bm = (B @ B.T) / self.n_sim
        a = np.linalg.solve(Bm, (B @ f.reshape(-1)) / self.n_sim)
        return np.linalg.lstsq(self.coef_map, a, rcond=None)[0]

    def rows_description(self, config):
        Kd = self.K_data
        desc = {"P": f"re k=0..{Kd}, im k=1..{Kd} of dP(c) ({2 * Kd + 1} rows)",
                "eQ": f"re k=0..{Kd}, im k=1..{Kd} of e^(P_bg(c)) dQ(c) ({2 * Kd + 1} rows)",
                "lam_c_grad": f"re/im k=1..{Kd} of dlambda(c) = dlambda_theta(c)/(ik) ({2 * Kd} rows)",
                "lam_c_mean": "k=0 row of dlambda(c) = dLambda(c), anchor at a (1 row)",
                "lam_a_grad": f"re/im k=1..{Kd} of dlambda(a) = dlambda_theta(a)/(ik) ({2 * Kd} rows)"}
        return {"blocks": list(CONFIG_BLOCKS[config]), "rows": int(self.matrix(config).shape[0]),
                "unknowns": int(self.n_unknowns), "detail": [desc[b] for b in CONFIG_BLOCKS[config]]}
