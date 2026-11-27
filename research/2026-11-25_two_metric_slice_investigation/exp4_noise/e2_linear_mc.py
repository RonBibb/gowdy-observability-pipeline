"""E2: linearized Monte Carlo of the noise-induced velocity error, all placements, large bandwidths.

Noise is drawn on the N_obs-point grid (polar-frame orbit components and lambda samples; a pointwise frame
rotation preserves white noise) from np.random.default_rng(5000 + seed), transformed by rfft/N_obs, and
passed through the per-mode BLUE estimator. The estimator is linear, so the error at noise sigma is sigma
times the error at sigma = 1; the truth does not enter (no truncation bias for a band-limited truth).
Checks the closed-form amplification A(K) of e1_summarize and reports the seed spread.

usage: python -B e2_linear_mc.py TRANSFER_DIR OUT_JSON N_obs n_seeds
"""
import glob
import json
import math
import os
import sys

import numpy as np

from e1_summarize import load
from gowdy_core import ARMS, CircularLoop, modal_rows, whitened_matrices

KS = (64, 128, 152, 160, 256, 466, 480, 512, 1024, 1574, 1600, 2048, 2351, 2400, 4095)


def per_mode_estimators(ks, W):
    G = {}
    for arm, mats in W.items():
        g = np.zeros((len(ks), 2, mats.shape[1]), dtype=complex)
        g[0, 0, :2] = np.linalg.pinv(mats[0][:2, :1])[0]
        g[1:] = np.linalg.pinv(mats[1:])
        G[arm] = g
    return G


def run(path, n_obs, n_seeds):
    meta, ks, Z, Zt = load(path)
    bg = CircularLoop(a=meta["a"], k0=meta["winding"], R0=meta["initial_radius"],
                      Rt0=meta["initial_radial_velocity"])
    _, lam_c, lam_a = modal_rows(bg, meta["c"], ks, Z, Zt, meta["terminal_radius"],
                                 meta["terminal_radial_rate"])
    G = per_mode_estimators(ks, whitened_matrices(ks, Z, lam_c, lam_a))
    kmax = min(len(ks) - 1, n_obs // 2 - 1)
    mult = np.where(np.arange(kmax + 1) == 0, 1.0, 2.0)
    errs = {arm: [] for arm in ARMS}
    for seed in range(n_seeds):
        eta = np.random.default_rng(5000 + seed).normal(size=(4, n_obs))
        spec = (np.fft.rfft(eta, axis=-1) / n_obs)[:, :kmax + 1].T          # (K+1, 4)
        for arm in ARMS:
            nrow = {"O": 2, "M1": 3, "M2": 4}[arm]
            e = np.einsum("kij,kj->ki", G[arm][:kmax + 1], spec[:, :nrow])
            errs[arm].append(np.cumsum(mult * np.sum(np.abs(e) ** 2, axis=1)))
    out = {"meta": meta, "n_obs": n_obs, "n_seeds": n_seeds, "by_K": {}}
    for K in KS:
        if K > kmax:
            continue
        row = {}
        for arm in ARMS:
            vals = np.sqrt(np.array([x[K] for x in errs[arm]]))   # error at sigma = 1
            blue = np.sum(mult[:K + 1] * np.sum(np.abs(G[arm][:K + 1]) ** 2, axis=(1, 2))) / n_obs
            row[arm] = {"mc_rms_error_per_unit_sigma": float(np.sqrt(np.mean(vals ** 2))),
                        "closed_form_rms_per_unit_sigma": float(math.sqrt(blue)),
                        "seed_min": float(vals.min()), "seed_max": float(vals.max()),
                        "seed_rel_std": float(np.std(vals) / np.mean(vals))}
        row["ratio_O_over_M1_mc"] = row["O"]["mc_rms_error_per_unit_sigma"] / row["M1"]["mc_rms_error_per_unit_sigma"]
        row["ratio_O_over_M2_mc"] = row["O"]["mc_rms_error_per_unit_sigma"] / row["M2"]["mc_rms_error_per_unit_sigma"]
        out["by_K"][str(K)] = row
    return out


if __name__ == "__main__":
    tdir, out, n_obs, n_seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    res = {}
    for path in sorted(glob.glob(os.path.join(tdir, "transfers_*.npz"))):
        name = os.path.basename(path)[len("transfers_"):-4]
        res[name] = run(path, n_obs, n_seeds)
        r = res[name]["by_K"]
        top = max(r, key=int)
        print(f"{name:30s} K={top}: O {r[top]['O']['mc_rms_error_per_unit_sigma']:.3e} "
              f"M1 {r[top]['M1']['mc_rms_error_per_unit_sigma']:.3e} "
              f"M2 {r[top]['M2']['mc_rms_error_per_unit_sigma']:.3e} "
              f"(closed form M1 {r[top]['M1']['closed_form_rms_per_unit_sigma']:.3e})", flush=True)
    json.dump(res, open(out, "w"), indent=1)
