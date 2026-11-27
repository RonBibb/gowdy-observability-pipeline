#!/usr/bin/env python3
"""Route B6: float map of the eps = 0 delay set (numerically observed; the certified statements are in b6_cert.py).

usage: python -B b6_delay_map.py OUTDIR SCRATCH
Writes OUTDIR/zeros_k_le_16.csv, OUTDIR/near_Z_check.json, OUTDIR/delay_map_summary.json, OUTDIR/profile_pi2.csv,
OUTDIR/profile_pi4.csv, OUTDIR/delay_map_decimated.csv, and the full grid to SCRATCH/delay_map_full.npz.

R_k(d) = 2|J0(2k)| / (|u_k(2+d)| <k> sqrt(1+2k^2)), u_k(t) = pi (J0(2k) Y0(kt) - Y0(2k) J0(kt)); R_0 = 1/(sqrt2 ln(c/2)).
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1, y0, y1

A0 = 2.0


def u(k, t):
    return math.pi * (j0(2 * k) * y0(k * t) - y0(2 * k) * j0(k * t))


def ud(k, t):
    return math.pi * k * (-j0(2 * k) * y1(k * t) + y0(2 * k) * j1(k * t))


def Rk(k, d):
    c = A0 + d
    if k == 0:
        return 1 / (math.sqrt(2) * abs(math.log(c / 2)))
    return 2 * abs(j0(2 * k)) / (abs(u(k, c)) * math.sqrt(1 + k * k) * math.sqrt(1 + 2 * k * k))


def Ak(k, dstar):
    c = A0 + dstar
    return 2 * abs(j0(2 * k)) / (abs(ud(k, c)) * math.sqrt(1 + k * k) * math.sqrt(1 + 2 * k * k))


def Cv_vec(d, K, snaps=()):
    """C_v^{(K)}(d) = max_{0 <= k <= K} R_k(d) and its argmax, vectorized over d; snapshots at K' in snaps."""
    best = 1 / (math.sqrt(2) * np.abs(np.log((A0 + d) / 2)))
    arg = np.zeros(d.shape, dtype=np.int32)
    c = A0 + d
    out = {}
    for k in range(1, K + 1):
        J, Y = j0(2 * k), y0(2 * k)
        uk = math.pi * (J * y0(k * c) - Y * j0(k * c))
        R = 2 * abs(J) / (np.abs(uk) * math.sqrt(1 + k * k) * math.sqrt(1 + 2 * k * k))
        m = R > best
        best = np.where(m, R, best)
        arg = np.where(m, k, arg)
        if k in snaps:
            out[k] = (best.copy(), arg.copy())
    if snaps:
        return out
    return best, arg


def zeros_table(kmax=16, dmax=3.0):
    rows = []
    for k in range(1, kmax + 1):
        grid = np.arange(1e-9, dmax, 0.05 / k)
        vals = [u(k, A0 + x) for x in grid]
        n = 0
        for i in range(len(grid) - 1):
            if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
                z = brentq(lambda x: u(k, A0 + x), grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15)
                n += 1
                nn = round(k * z / math.pi)
                cm = A0 + nn * math.pi / k
                mcm = nn * math.pi / k - (1 / 16 - 1 / (8 * cm)) / k ** 2
                rows.append({"k": k, "n": nn, "d_star": z, "mcmahon": mcm, "mcmahon_err": mcm - z,
                             "A_k": Ak(k, z), "J0_2k": j0(2 * k), "in_window_0.04_2.96": bool(0.04 < z < 2.96)})
    return rows


def near_Z_check(zrows):
    out = []
    pick = [(2, 1), (4, 1), (4, 2), (3, 1), (6, 3)]
    for (k, n) in pick:
        z = [r for r in zrows if r["k"] == k and r["n"] == n][0]
        ds, A = z["d_star"], z["A_k"]
        for s in (1, -1):
            for delta in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                d = ds + s * delta
                Rcrit = Rk(k, d)
                allR = [Rk(j, d) for j in range(0, 513)]
                out.append({"k": k, "n": n, "d_star": ds, "delta": s * delta, "A_k": A, "R_k_times_delta_over_A": Rcrit * delta / A,
                            "Cv_K512": max(allR), "argmax": int(np.argmax(allR)),
                            "Cv_times_delta_over_A": max(allR) * delta / A})
    return out


def main(outdir, scratch):
    t0 = time.time()
    zrows = zeros_table()
    with open(os.path.join(outdir, "zeros_k_le_16.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zrows[0].keys()))
        w.writeheader()
        for r in zrows:
            w.writerow(r)
    nz = near_Z_check(zrows)
    json.dump({"doc": "C_v(d) |d - d*| / A_k near five bad delays (float, K = 512)", "rows": nz},
              open(os.path.join(outdir, "near_Z_check.json"), "w"), indent=1)
    print("zeros and near-Z done", round(time.time() - t0, 1), flush=True)
    # profiles near pi/2 and pi/4
    for name, d0, lo, hi, h in (("pi2", math.pi / 2, -0.012, 0.004, 2e-6), ("pi4", math.pi / 4, -0.006, 0.002, 1e-6)):
        d = d0 + np.arange(lo, hi + h / 2, h)
        Cv, arg = Cv_vec(d, 1024)
        with open(os.path.join(outdir, f"profile_{name}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["d", "d_minus_" + name, "Cv_K1024", "argmax_k"])
            for x, cv, a in zip(d, Cv, arg):
                w.writerow([f"{x:.9f}", f"{x - d0:.9f}", f"{cv:.6g}", int(a)])
        print("profile", name, round(time.time() - t0, 1), flush=True)
    # full grid on [0.04, 2.96]
    h = 1e-5
    d = np.arange(0.04, 2.96 + h / 2, h)
    res = {}
    full = {}
    snap = Cv_vec(d, 1024, snaps=(64, 256, 1024))
    for K in (64, 256, 1024):
        Cv, arg = snap[K]
        full[f"Cv_K{K}"] = Cv.astype(np.float32)
        full[f"arg_K{K}"] = arg.astype(np.int16)
        thr = [20, 25, 30, 50, 100, 200, 500, 1000, 10000]
        frac = {str(M): float(np.mean(Cv > M)) for M in thr}
        res[f"K{K}"] = {"fraction_of_grid_with_Cv_above_M": frac,
                        "M_times_fraction_times_length": {str(M): float(M * np.mean(Cv > M) * 2.92) for M in thr},
                        "median_Cv": float(np.median(Cv)), "p90": float(np.quantile(Cv, 0.9)),
                        "p99": float(np.quantile(Cv, 0.99)), "max_on_grid": float(Cv.max()),
                        "argmax_share": {str(k): float(np.mean(arg == k)) for k in (0, 1, 2, 3, 4, 5, 6, 8)}}
        print("grid K", K, round(time.time() - t0, 1), json.dumps(res[f"K{K}"]["fraction_of_grid_with_Cv_above_M"]), flush=True)
    np.savez_compressed(os.path.join(scratch, "delay_map_full.npz"), d=d, **full)
    with open(os.path.join(outdir, "delay_map_decimated.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "Cv_K64", "Cv_K256", "Cv_K1024", "argmax_K1024"])
        for i in range(0, len(d), 200):
            w.writerow([f"{d[i]:.6f}", f"{full['Cv_K64'][i]:.6g}", f"{full['Cv_K256'][i]:.6g}",
                        f"{full['Cv_K1024'][i]:.6g}", int(full['arg_K1024'][i])])
    # proved measure bound |{C_v > M} cap (0.04, 2.96)| <= sum_k [(D(k + 1/(32k) + 1/(64k^2)) + 2 r_k)/pi + 1] 2 r_k / (k - 1/(64k^2)),
    # r_k = (pi/2) sqrt(c_max/pi) k^{-3/2} / M (from R_k <= sqrt(c/pi) k^{-3/2}/|sin phi_k|, |sin x| >= (2/pi) dist(x, pi Z)),
    # plus the k = 0 set {1/(sqrt2 ln(c/2)) > M}.
    D, cmax = 2.92, 4.96
    bound = {}
    for M in (25, 50, 100, 200, 500, 1000, 10000):
        s = 0.0
        for k in range(1, 200001):
            r = (math.pi / 2) * math.sqrt(cmax / math.pi) * k ** -1.5 / M
            s += ((D * (k + 1 / (32 * k) + 1 / (64 * k * k)) + 2 * r) / math.pi + 1) * 2 * r / (k - 1 / (64 * k * k))
        s += 2 * 1.0 * (200000 ** -0.5) * D * math.sqrt(cmax / math.pi) / M * 1.01   # tail k > 2e5 (integral bound)
        d0 = 2 * (math.exp(1 / (math.sqrt(2) * M)) - 1)                              # R_0 > M iff d < d0
        s0 = max(0.0, d0 - 0.04)
        bound[str(M)] = {"measure_bound": s + s0, "as_fraction_of_window": (s + s0) / D}
    res["proved_measure_bound"] = bound
    res["zeros_in_window_k_le_16"] = sum(1 for r in zrows if r["in_window_0.04_2.96"])
    res["grid"] = {"lo": 0.04, "hi": 2.96, "h": h, "n": int(len(d))}
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(outdir, "delay_map_summary.json"), "w"), indent=1)
    print(json.dumps(res["proved_measure_bound"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
