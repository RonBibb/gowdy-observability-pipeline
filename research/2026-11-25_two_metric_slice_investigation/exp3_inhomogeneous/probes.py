"""High-frequency window probes of the exact linearized map versus the principal prediction.

For a carrier kappa the inputs are the modes kappa + 4j, |j| <= Jw, both components, evolved with the
exact coordinate linearization (Bloch carrier form).  The principal prediction is sigma_min of the
transport operator on the same window at phi = -2 kappa d (principal.PrincipalOperator).

Usage: python -B probes.py <tag> <rtol> <workers> <quotient> <eps> <Jw> <kappa1,kappa2,...> > out.json
"""
import json
import math
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np

from ernst_background import Ernst, golden_delay
from linearized_observation import BlochGrid, evolve, observation_columns, CHANNEL_SETS
from principal import PrincipalOperator

PRINCIPAL_CHANNELS = {"two_full_metrics": ("orbit", "Rc", "Ra"),
                      "terminal_metric_initial_orbit": ("orbit", "Rc"),
                      "orbit_only": ("orbit",),
                      "orbit_plus_initial_metric": ("orbit", "Ra")}


def window_matrix(cols, channel_set):
    blocks = []
    for name in CHANNEL_SETS[channel_set]:
        if name == "Lam":
            continue  # no zero mode in a high window
        blocks.append(cols[name])
    return np.concatenate(blocks, axis=1).T


def probe(args):
    kappa, rtol, quotient, eps, Jw = args
    bg = Ernst(eps=eps)
    d = golden_delay(quotient)
    n = 32 * math.ceil(2 * (Jw + 40) / 32)
    grid = BlochGrid(bg.k0, n, kappa)
    ks = np.array([kappa + bg.k0 * j for j in range(-Jw, Jw + 1)])
    t0 = time.time()
    Y0, YT, lam, labels, info = evolve(bg, grid, ks, ("P", "Q"), d, rtol)
    cols = observation_columns(bg, grid, Y0, YT, lam, d, s=0)
    wall = time.time() - t0
    edge = float(np.max(np.abs(np.concatenate([cols["OP"], cols["OQ"], cols["Rc"]], axis=1))
                        [:, np.argsort(-np.abs(grid.m))[:4]]))
    phi = (-2 * kappa * d) % (2 * math.pi)
    op = PrincipalOperator(bg, d, Jw)
    res = {"kappa": int(kappa), "class": int(kappa % bg.k0), "kappa_d_mod_pi": float((kappa * d) % math.pi),
           "abs_sin_kappa_d": abs(math.sin(kappa * d)), "phi": phi, "grid": n, "nfev": info["nfev"],
           "wall_seconds": wall, "max_entry_at_grid_edge": edge, "channel_sets": {}}
    for cs in CHANNEL_SETS:
        A = window_matrix(cols, cs)
        U, S, Vh = np.linalg.svd(A, full_matrices=False)
        v = np.abs(Vh[-1]) ** 2
        rel = np.array([(lab[1] - kappa) // bg.k0 for lab in labels])
        comp = np.array([lab[0] for lab in labels])
        pred = op.smallest(phi, PRINCIPAL_CHANNELS[cs], count=3)
        res["channel_sets"][cs] = {
            "sigma_min": float(S[-1]), "three_smallest": [float(x) for x in S[-3:][::-1]],
            "principal_three_smallest": [float(x) for x in pred],
            "relative_error_vs_principal": float(abs(S[-1] - pred[0]) / pred[0]) if pred[0] > 0 else None,
            "kappa_times_abs_difference": float(kappa * abs(S[-1] - pred[0])),
            "minimizer_relative_mode_mass": {str(j): float(v[rel == j].sum()) for j in range(-3, 4)},
            "minimizer_window_edge_mass_|j|>Jw-4": float(v[np.abs(rel) > Jw - 4].sum()),
            "minimizer_P_mass": float(v[comp == "P"].sum()),
        }
    return res


if __name__ == "__main__":
    tag, rtol, workers, quotient, eps, Jw = (sys.argv[1], float(sys.argv[2]), int(sys.argv[3]),
                                             int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]))
    kappas = [int(x) for x in sys.argv[7].split(",")]
    t0 = time.time()
    jobs = [(k, rtol, quotient, eps, Jw) for k in sorted(kappas, reverse=True)]
    out = {"platform": platform.platform(), "tag": tag, "rtol": rtol, "quotient": quotient,
           "delay": golden_delay(quotient), "eps": eps, "Jw": Jw, "probes": []}
    with Pool(workers) as pool:
        for res in pool.imap_unordered(probe, jobs):
            out["probes"].append(res)
            out["probes"].sort(key=lambda r: r["kappa"])
            with open(f"/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous/{tag}_progress.json",
                      "w") as fh:
                json.dump(out, fh, indent=1)
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
