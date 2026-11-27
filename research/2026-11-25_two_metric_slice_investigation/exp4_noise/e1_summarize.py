"""Summaries of the E1 transfers: energy-normalized gains and exact white-noise amplification.

Noise model (shared by every arm): iid N(0, sigma^2) at each of N sample points on the orthonormal-frame
orbit components (dP, e^P dQ) and on the metric potentials lambda(c) [and lambda(a)]. A pointwise frame
rotation keeps this noise white, so every rotating-frame Fourier coefficient carries noise of variance
sigma^2/N per row. The lambda rows are the Fourier coefficients lambda_k = lambda_theta,k/(ik) of the
differentiated potential (see gowdy_core.whitened_matrices).

Estimator: band-limited least squares per mode |k| <= K (sharp cutoff); "blue" uses the inverse noise
covariance (whitened rows), "energy" uses the manuscript's energy normalization of the rows.
Expected squared L2 velocity error: (sigma^2/N) * A(K)^2, A(K)^2 = |G_0|^2 + 2 sum_{k=1}^K |G_k|_F^2.
The k = 0 unknown is f_R only (momentum constraint: the zero mode of f_phi vanishes).

usage: python -B e1_summarize.py TRANSFER_DIR OUT_JSON
"""
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

from gowdy_core import (ARMS, CircularLoop, energy_matrices, modal_rows, smallest_singular,
                        whitened_matrices)

REPORT_K = (16, 32, 64, 100, 128, 152, 153, 160, 256, 466, 467, 512, 623, 624, 1024, 1574, 1575,
            1600, 2048, 2351, 2352, 3000, 4096, 6000, 8192)


def load(path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    return meta, data["ks"], data["Z"], data["Zt"]


def estimator_norms(mats, ks, weights=None):
    """Frobenius norm^2 of the per-mode least-squares estimator (rows weighted by `weights`)."""
    out = np.empty(len(ks))
    for i, k in enumerate(ks):
        A = mats[i]
        W = np.ones(A.shape[0]) if weights is None else weights[i]
        if k == 0:
            A = A[:, :1]
            if A.shape[0] > 2:
                A, W = A[:2], W[:2]
        G = np.linalg.pinv(W[:, None] * A) * W[None, :]
        out[i] = float(np.sum(np.abs(G) ** 2))
    return out


def energy_row_weights(bg, c, ks, arm):
    w = math.sqrt(c / bg.a)
    orbit = w * np.sqrt(1.0 + ks * ks)
    cols = [orbit, orbit]
    if arm in ("M1", "M2"):
        cols.append((w / c) * ks)          # lambda_k row = lambda_theta row / (i k)
    if arm == "M2":
        cols.append(ks / bg.a)
    return np.stack(cols, axis=1)


def summarize(path):
    meta, ks, Z, Zt = load(path)
    bg = CircularLoop(a=meta["a"], k0=meta["winding"], R0=meta["initial_radius"],
                      Rt0=meta["initial_radial_velocity"])
    assert bg.Rt0 == meta["initial_radial_velocity"]
    c = meta["c"]
    Rc, Rtc = meta["terminal_radius"], meta["terminal_radial_rate"]
    _, lam_c, lam_a = modal_rows(bg, c, ks, Z, Zt, Rc, Rtc)
    E = energy_matrices(bg, c, ks, Z, lam_c, lam_a)
    Wm = whitened_matrices(ks, Z, lam_c, lam_a)
    kf = ks.astype(float)
    res = {"meta": meta, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
           "arms": {}}
    mult = np.where(ks == 0, 1.0, 2.0)
    for arm in ARMS:
        gains = smallest_singular(E[arm])
        gains_constrained = gains.copy()
        gains_constrained[0] = float(np.linalg.norm(E[arm][0][:, 0]))
        blue = estimator_norms(Wm[arm], ks)
        energy = estimator_norms(Wm[arm], ks, energy_row_weights(bg, c, kf, arm))
        A2_blue = np.cumsum(mult * blue)
        A2_energy = np.cumsum(mult * energy)
        order = np.argsort(gains[1:])[:12] + 1
        rep = {}
        for K in REPORT_K:
            if K > ks[-1]:
                continue
            rep[str(K)] = {"min_gain": float(np.min(gains[:K + 1])),
                           "argmin_gain": int(np.argmin(gains[:K + 1])),
                           "min_gain_k_ge_1": float(np.min(gains[1:K + 1])),
                           "argmin_gain_k_ge_1": int(np.argmin(gains[1:K + 1]) + 1),
                           "A_blue": float(math.sqrt(A2_blue[K])),
                           "A_energy_weights": float(math.sqrt(A2_energy[K]))}
        res["arms"][arm] = {
            "gain_k0_unconstrained": float(gains[0]),
            "gain_k0_constrained": float(gains_constrained[0]),
            "weakest_modes": [{"k": int(k), "gain": float(gains[k])} for k in order],
            "by_bandwidth": rep,
            "median_gain_upper_half": float(np.median(gains[len(gains) // 2:])),
        }
        np.save(path.replace(".npz", f"_{arm}_gains.npy"), gains)
        np.save(path.replace(".npz", f"_{arm}_A2blue.npy"), A2_blue)
        np.save(path.replace(".npz", f"_{arm}_blue_mode.npy"), blue)
    return res


if __name__ == "__main__":
    tdir, out = sys.argv[1], sys.argv[2]
    paths = sorted(glob.glob(os.path.join(tdir, "transfers_*.npz")))
    result = {os.path.basename(p)[len("transfers_"):-4]: summarize(p) for p in paths}
    with open(out, "w") as fh:
        json.dump(result, fh, indent=1)
    for name, r in result.items():
        m = r["meta"]
        line = [f"{name:32s} d={m['delay']:.6f} psi/pi={m['psi_over_pi']:.5f} R(c)={m['terminal_radius']:+.4f}"]
        for arm in ARMS:
            br = r["arms"][arm]["by_bandwidth"]
            top = str(max(int(x) for x in br))
            line.append(f"{arm}: ming={br[top]['min_gain_k_ge_1']:.3e}@{br[top]['argmin_gain_k_ge_1']} "
                        f"A(K={top})={br[top]['A_blue']:.3e}")
        print(" | ".join(line))
