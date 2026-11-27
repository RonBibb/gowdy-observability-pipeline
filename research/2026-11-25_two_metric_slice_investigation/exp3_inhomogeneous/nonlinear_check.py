"""Nonlinear check of the weakest linearized direction found by the ladder.

Perturb the background initial velocity by +-eta f (f real, from the minimizing singular vector), evolve
the FULL nonlinear Gowdy equations with lambda (independent full-grid solver of validate_setup.py),
and compare the two-full-metric data difference with eta * L f.  Also reports the data separation
||D(eta f) - D(-eta f)|| / (2 eta ||f||) at several eta.

Usage: python -B nonlinear_check.py <ladder json> <channel set> <N> <rtol> > out.json
"""
import json
import math
import platform
import sys
import time

import numpy as np

from ernst_background import Ernst, golden_delay
from validate_setup import nonlinear_observe, full_grid
from ladder_analyze import load_class, admissible_basis, matrix_for


def weighted_data_norm(bg, delay, D, n, s=0):
    """Two-full-metric norm of a data difference D (dict of grid arrays), weights as in the ladder."""
    a, c = bg.a, bg.a + delay
    k = np.fft.fftfreq(n, 1.0 / n)
    kw = np.sqrt(1 + k ** 2)
    scale = math.sqrt(c / a)
    Pc = bg.fields(c, full_grid(n))["P"]
    OP = np.fft.fft(D["P"]) / n
    OQ = np.fft.fft(np.exp(Pc) * D["Q"]) / n
    Rc = np.fft.fft(D["lam_th_c"]) / n
    Ra = np.fft.fft(D["lam_th_a"]) / n
    lam_mean = np.mean(D["lam"])
    parts = {"OP": scale * kw * OP, "OQ": scale * kw * OQ, "Rc": scale / (2 * c) * Rc,
             "Ra": Ra / (2 * a), "Lam": np.array([scale / (2 * c) * lam_mean])}
    return parts


if __name__ == "__main__":
    ladder_tag, channel_set, N, rtol = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    t0 = time.time()
    bg = Ernst()
    d = golden_delay(16)
    best = None
    for r in range(3):
        inputs, cols, k_union = load_class(ladder_tag, r, 0)
        E, labels = admissible_basis(inputs, r)
        adm = {ch: E.T @ v for ch, v in cols.items()}
        sel = np.array([(4 if l[1] == "sin4" else abs(int(l[1]))) <= N for l in labels])
        A = matrix_for(adm, channel_set, sel)
        U, S, Vh = np.linalg.svd(A, full_matrices=False)
        if best is None or S[-1] < best[0]:
            best = (float(S[-1]), r, Vh[-1].conj(), [l for l, keep in zip(labels, sel) if keep])
    sigma, r, v, labels = best
    kmax = max(4 if l[1] == "sin4" else abs(int(l[1])) for l in labels)
    n = 1
    while n < 4 * kmax + 256:
        n *= 2
    th = full_grid(n)
    fields = {"P": np.zeros(n, dtype=complex), "Q": np.zeros(n, dtype=complex)}
    for coef, (comp, k) in zip(v, labels):
        if k == "sin4":
            fields[comp] += coef * (np.exp(4j * th) - np.exp(-4j * th)) / math.sqrt(2)
        else:
            fields[comp] += coef * np.exp(1j * int(k) * th)
    eminusPa = np.exp(-bg.fields(bg.a, th)["P"])
    results = {"platform": platform.platform(), "ladder_tag": ladder_tag, "channel_set": channel_set, "N": N,
               "linear_sigma_min": sigma, "class": r, "grid": n, "parts": []}
    for part_name, take in (("real_part", np.real), ("imag_part", np.imag)):
        fP, fQ = take(fields["P"]), take(fields["Q"])
        fnorm = math.sqrt(np.mean(fP ** 2 + fQ ** 2))
        if fnorm < 1e-12:
            continue
        entry = {"part": part_name, "f_L2": fnorm, "eta": []}
        for eta in (1e-3, 1e-4, 1e-5):
            Dp = nonlinear_observe(bg, n, d, eta * fP, eta * eminusPa * fQ, rtol)
            Dm = nonlinear_observe(bg, n, d, -eta * fP, -eta * eminusPa * fQ, rtol)
            diff = {key: (Dp[key] - Dm[key]) / (2 * eta) for key in ("P", "Q", "lam", "lam_th_c", "lam_th_a")}
            parts = weighted_data_norm(bg, d, diff, n)
            from linearized_observation import CHANNEL_SETS
            gain = math.sqrt(sum(np.sum(np.abs(parts[ch]) ** 2) for ch in CHANNEL_SETS[channel_set])) / fnorm
            entry["eta"].append({"eta": eta, "nonlinear_central_difference_gain": gain})
        results["parts"].append(entry)
    results["wall_seconds"] = time.time() - t0
    print(json.dumps(results, indent=1))
