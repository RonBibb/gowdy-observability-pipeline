"""Compute columns of the exact linearized observation map, class by class and band by band.

Usage: python -B ladder_columns.py <tag> <rtol> <Nmax> <workers> [branch] [delay_quotient] [eps]
Writes <scratch>/<tag>/class<r>_band<b>.npz and a JSON log on stdout.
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
from linearized_observation import BlochGrid, evolve, input_modes, observation_columns

SCRATCH = "/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous"
MARGIN = 64


def bands_for(Nmax):
    edges = [-1, 64]
    while edges[-1] < Nmax:
        edges.append(min(2 * edges[-1], Nmax))
    return [(edges[i] + 1, edges[i + 1]) for i in range(len(edges) - 1)]


def grid_size(kmax, k0):
    need = 2 * (kmax + MARGIN) // k0 + 8
    # smallest 2^a 3^b >= need
    best = None
    for p2 in range(4, 16):
        for p3 in range(0, 5):
            v = 2 ** p2 * 3 ** p3
            if v >= need and (best is None or v < best):
                best = v
    return best


def job(args):
    tag, r, band_index, chunk, ks, kmax, rtol, branch, quotient, eps = args
    path = os.path.join(SCRATCH, tag, f"class{r}_band{band_index}_chunk{chunk}.npz")
    if os.path.exists(path):
        return {"class": r, "band": band_index, "chunk": chunk, "skipped": True}
    bg = Ernst(eps=eps) if branch == "plus" else Ernst(eps=eps).other_branch()
    d = golden_delay(quotient)
    ks = np.array(ks, dtype=np.int64)
    kmin = int(np.min(np.abs(ks)))
    n = grid_size(kmax, bg.k0)
    grid = BlochGrid(bg.k0, n, r)
    t0 = time.time()
    Y0, YT, lam, labels, info = evolve(bg, grid, ks, ("P", "Q"), d, rtol)
    cols = observation_columns(bg, grid, Y0, YT, lam, d, s=0)
    cols1 = observation_columns(bg, grid, Y0, YT, lam, d, s=1)
    wall = time.time() - t0
    top = np.max(np.abs(np.concatenate([cols["OP"], cols["OQ"], cols["Rc"]], axis=1))[:, np.argsort(-np.abs(grid.k))[:4]])
    np.savez(path, k_out=grid.k, k_in=np.array([lab[1] for lab in labels]),
             comp_in=np.array([lab[0] for lab in labels]),
             **{f"s0_{key}": val for key, val in cols.items()},
             **{f"s1_{key}": val for key, val in cols1.items()})
    return {"class": r, "band": band_index, "chunk": chunk, "kmin": int(kmin), "kmax": int(kmax), "inputs": len(labels),
            "grid": n, "nfev": info["nfev"], "wall_seconds": wall, "max_entry_top4_grid_modes": float(top)}


if __name__ == "__main__":
    tag, rtol, Nmax, workers = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    branch = sys.argv[5] if len(sys.argv) > 5 else "plus"
    quotient = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    eps = float(sys.argv[7]) if len(sys.argv) > 7 else 0.12
    os.makedirs(os.path.join(SCRATCH, tag), exist_ok=True)
    k0 = 4
    jobs = []
    chunk_modes = int(os.environ.get("EXP3_CHUNK_MODES", "128"))
    for b, (kmin, kmax) in enumerate(bands_for(Nmax)):
        for r in range(k0 // 2 + 1):
            ks = input_modes(k0, r, kmax, kmin)
            for c, start in enumerate(range(0, len(ks), chunk_modes)):
                part = [int(x) for x in ks[start:start + chunk_modes]]
                jobs.append((tag, r, b, c, part, kmax, rtol, branch, quotient, eps))
    jobs.sort(key=lambda j: -(j[5] ** 2) * len(j[4]))  # biggest first
    t0 = time.time()
    log = {"platform": platform.platform(), "tag": tag, "rtol": rtol, "Nmax": Nmax, "branch": branch,
           "delay_quotient": quotient, "delay": golden_delay(quotient), "eps": eps, "jobs": []}
    with Pool(workers) as pool:
        for res in pool.imap_unordered(job, jobs):
            log["jobs"].append(res)
            with open(os.path.join(SCRATCH, tag, "progress.json"), "w") as fh:
                json.dump(log, fh, indent=1)
    log["wall_seconds"] = time.time() - t0
    print(json.dumps(log, indent=1))
