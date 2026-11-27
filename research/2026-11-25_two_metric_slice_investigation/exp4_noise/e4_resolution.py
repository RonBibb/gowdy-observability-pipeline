"""E4: what a finite-resolution measurement buys (linear theory from the E1 transfers).

For a truth drawn from a Gaussian prior with per-mode variance s_k = C (1+k^2)^(-p) (both polar components,
zero mode of f_phi excluded, normalized to unit expected L2 norm), white sample noise sigma on N_obs points:
  * truncated least squares at bandwidth K: E^2(K) = (sigma^2/N) A(K)^2 + sum_{|k|>K} 2 s_k (bias);
    report the optimal K*(sigma) and E*(sigma);
  * Wiener (LMMSE, oracle prior): E_W^2 = sum_k mult tr[(s_k^{-1} I + A_k^* A_k / sigma_m^2)^{-1}],
    the best any linear estimator can do with this measurement and prior; weak modes are shrunk, not inverted.
Also reports the resolved bandwidth K_res(sigma): the largest K such that every mode k <= K has
per-mode Wiener error below half its prior variance.

usage: python -B e4_resolution.py TRANSFER_DIR OUT_JSON N_obs
"""
import glob
import json
import math
import os
import sys

import numpy as np

from e1_summarize import load
from gowdy_core import ARMS, CircularLoop, modal_rows, whitened_matrices

SIGMAS = tuple(10.0 ** e for e in np.arange(-12, -1.9, 0.5))
PS = (1.5, 2.0, 3.0)


def prior(ks, p):
    s = (1.0 + ks.astype(float) ** 2) ** (-p)
    total = s[0] + 2 * np.sum(2 * s[1:])           # k = 0: f_R only; k >= 1: two components, +-k
    return s / total


def analyse(path, n_obs):
    meta, ks, Z, Zt = load(path)
    bg = CircularLoop(a=meta["a"], k0=meta["winding"], R0=meta["initial_radius"],
                      Rt0=meta["initial_radial_velocity"])
    _, lam_c, lam_a = modal_rows(bg, meta["c"], ks, Z, Zt, meta["terminal_radius"],
                                 meta["terminal_radial_rate"])
    W = whitened_matrices(ks, Z, lam_c, lam_a)
    mult = np.where(ks == 0, 1.0, 2.0)
    out = {"meta": meta, "n_obs": n_obs, "results": {}}
    for arm in ARMS:
        mats = W[arm]
        gram = np.einsum("kri,krj->kij", mats.conj(), mats)          # A^* A per mode (2x2)
        gram[0] = 0.0
        gram[0, 0, 0] = np.sum(np.abs(mats[0][:2, 0]) ** 2)
        blue = np.empty(len(ks))
        blue[0] = 1.0 / gram[0, 0, 0].real
        blue[1:] = np.real(np.trace(np.linalg.inv(gram[1:]), axis1=1, axis2=2))
        A2 = np.cumsum(mult * blue)
        arm_out = {}
        for p in PS:
            s = prior(ks, p)
            dof = np.where(ks == 0, 1.0, 2.0)
            tail = np.concatenate([np.cumsum((mult * dof * s)[::-1])[::-1][1:], [0.0]])
            rows = []
            for sigma in SIGMAS:
                sm2 = sigma * sigma / n_obs
                Kmax = min(len(ks) - 1, n_obs // 2 - 1)
                E2 = sm2 * A2[:Kmax + 1] + tail[:Kmax + 1]
                Kstar = int(np.argmin(E2))
                # Wiener per mode
                eye = np.eye(2)[None]
                post = np.linalg.inv(eye / s[1:Kmax + 1, None, None] + gram[1:Kmax + 1] / sm2)
                wmode = np.real(np.trace(post, axis1=1, axis2=2))
                w0 = 1.0 / (1.0 / s[0] + gram[0, 0, 0].real / sm2)
                EW2 = w0 + 2 * np.sum(wmode) + tail[Kmax]
                resolved = wmode < 0.5 * 2 * s[1:Kmax + 1]
                Kres = int(np.argmin(resolved)) if not resolved.all() else Kmax
                rows.append({"sigma": sigma, "K_star": Kstar, "E_trunc_opt": float(math.sqrt(E2[Kstar])),
                             "E_wiener": float(math.sqrt(EW2)), "K_resolved": Kres,
                             "E_trunc_at_K": {str(K): float(math.sqrt(E2[K]))
                                              for K in (64, 128, 256, 512, 1024, 2048, 4096) if K <= Kmax}})
            arm_out[f"p={p}"] = rows
        out["results"][arm] = arm_out
    return out


if __name__ == "__main__":
    tdir, out, n_obs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    res = {}
    for path in sorted(glob.glob(os.path.join(tdir, "transfers_*.npz"))):
        name = os.path.basename(path)[len("transfers_"):-4]
        res[name] = analyse(path, n_obs)
    json.dump(res, open(out, "w"), indent=1)
    for name in ("short_d0.02", "psi_pi", "psi_pi_times_1+1e-02"):
        if name not in res:
            continue
        print(name)
        for arm in ARMS:
            rows = res[name]["results"][arm]["p=2.0"]
            print("  ", arm, [(f"{r['sigma']:.0e}", r["K_star"], f"{r['E_trunc_opt']:.2e}",
                               f"{r['E_wiener']:.2e}", r["K_resolved"]) for r in rows[::4]])
