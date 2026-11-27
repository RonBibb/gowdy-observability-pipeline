"""Proof-ingredient checks on the circular loop with the independent mpmath frame solver.

(a) Transported projection / derivative counts at d=0.02: k*|M_exact - M_principal| over k in [50, 12800].
(b) Irrational weak-mode construction (orbit only) at d=0.02: record near-resonances of the principal symbol
    up to k ~ 6e4, exact orbit-only and full-metric gains on each.
(c) Rational cycle closure at d=pi/16 (q=16): holonomy angle, the factorization bound |sin(qW)|/q, the principal
    minimum and exact gains, for initial radii 0, 0.08, 0.32.
"""
import json
import math
import platform
import sys
import time

import mpmath as mp

import frame_mp as fm

A, K0 = "1.6", 4


def gains(d, k, R0, macro_per_phase=0.7, depth=10):
    macro = max(8, int(math.ceil(float(k) * float(d) * macro_per_phase)) + 4)
    res = fm.forward_transfer(A, d, k, K0, R0, macro=macro, depth=depth)
    obs = fm.observation_matrices(res, A, k, K0)
    pr = fm.principal_matrices(res, A, k, K0)
    so, sf = fm.sv2(obs["orbit"]), fm.sv2(obs["full"])
    po, pf = fm.sv2(pr["orbit"]), fm.sv2(pr["full"])
    return res, obs, pr, so, sf, po, pf, macro


def part_a():
    rows = []
    for k in (50, 100, 200, 400, 800, 1575, 1600, 3200, 6400, 12800):
        res, obs, pr, so, sf, po, pf, macro = gains("0.02", k, "0.32")
        diff = mp.norm(obs["full"] - pr["full"], 2)
        rows.append({"k": k, "macro": macro, "orbit_exact": mp.nstr(so[1], 12), "orbit_principal": mp.nstr(po[1], 12),
                     "full_exact": mp.nstr(sf[1], 12), "full_principal": mp.nstr(pf[1], 12),
                     "metric_row_norm": mp.nstr(mp.norm(obs["metric_row"], 2), 10),
                     "k_times_frobenius_exact_minus_principal": mp.nstr(k * diff, 10),
                     "gbs_change": mp.nstr(res["gbs_last_column_change"], 3)})
        print("a", rows[-1], file=sys.stderr, flush=True)
    vals = [float(r["k_times_frobenius_exact_minus_principal"]) for r in rows if r["k"] >= 100]
    return {"rows": rows, "max_over_min_k_times_diff_for_k_ge_100": max(vals) / min(vals)}


def part_b():
    d = mp.mpf("0.02")
    bg = fm.background(A, "0.02", K0, "0.32")
    W = bg["W"]
    records = []
    best = mp.inf
    for m in range(1, 400):
        for sgn in (1, -1):
            kstar = (m * mp.pi + sgn * W) / d
            k = int(mp.nint(kstar))
            if k < 100:
                continue
            g = abs(mp.sin(k * d - sgn * W))
            if g < best:
                best = g
                records.append((k, sgn, g))
    rows = []
    for k, sgn, g in records:
        if k > 70000:
            break
        t0 = time.time()
        res, obs, pr, so, sf, po, pf, macro = gains("0.02", k, "0.32")
        rows.append({"k": k, "resonant_polarization_sign": sgn, "principal_orbit_gain": mp.nstr(po[1], 10),
                     "exact_orbit_gain": mp.nstr(so[1], 12), "exact_full_metric_gain": mp.nstr(sf[1], 12),
                     "principal_full_metric_gain": mp.nstr(pf[1], 10),
                     "k_times_exact_orbit_gain": mp.nstr(k * so[1], 8), "seconds": round(time.time() - t0, 1)})
        print("b", rows[-1], file=sys.stderr, flush=True)
    return {"accumulated_connection_W": mp.nstr(W, 20), "rows": rows,
            "limit_full_metric_gain_at_resonance_|sin 2W|/sqrt2": mp.nstr(abs(mp.sin(2 * W)) / mp.sqrt(2), 12)}


def part_c():
    out = []
    q = 16
    d = mp.pi / q
    for R0 in ("0", "0.08", "0.32"):
        bg = fm.background(A, d, K0, R0)
        W = bg["W"]
        angle = -2 * q * (W - K0 * d)          # holonomy angle mod 2pi (2 q k0 d = 8 pi)
        closure_bound = abs(mp.sin(q * W)) / q  # principal orbit gain >= |sin(qW)|/q for all k
        kd_mod = [((k * d) % mp.pi) for k in range(q)]
        principal_min = min(min(abs(mp.sin(x + W)), abs(mp.sin(x - W))) for x in kd_mod)
        probes = []
        for k in (12, 20, 156, 476, 956, 2044):
            res, obs, pr, so, sf, po, pf, macro = gains(d, k, R0)
            probes.append({"k": k, "exact_orbit_gain": mp.nstr(so[1], 10), "principal_orbit_gain": mp.nstr(po[1], 10),
                           "k_times_exact_orbit_gain": mp.nstr(k * so[1], 8)})
        row = {"R_a": R0, "delay": mp.nstr(d, 17), "W": mp.nstr(W, 17),
               "holonomy_angle_mod_2pi": mp.nstr(angle, 12),
               "sigma_min(I-H_d)=2|sin(angle/2)|": mp.nstr(2 * abs(mp.sin(angle / 2)), 12),
               "closure_bound_|sin(qW)|/q": mp.nstr(closure_bound, 12),
               "principal_min_over_all_k": mp.nstr(principal_min, 12),
               "probes": probes}
        print("c", row, file=sys.stderr, flush=True)
        out.append(row)
    return out


if __name__ == "__main__":
    mp.mp.dps = 30
    t0 = time.time()
    out = {"platform": platform.platform(), "dps": mp.mp.dps}
    out["a_principal_remainder"] = part_a()
    out["c_rational_closure"] = part_c()
    out["b_irrational_weak_modes"] = part_b()
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout, indent=2)
    print()
