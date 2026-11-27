"""Route T1 step 4: apply the linearized field map (and readings) to externally supplied velocity directions.

Input: a route 6B direction file (an_K*_dirs.json: entries with eps, K, sectors{E,O}{fP_fourier, fQ_fourier, gain}) in
route 3-4 conventions (f_P = dP_t(2), f_Q = e^{P(2)} dQ_t(2), complex Fourier coefficients, unit L2 norm). Each direction
is integrated as a single input of t1_maps.T1System (full linearization, no expansion), backward to t = 2 + pi/2 for the
readings and forward to tau_end for the fields. Reported: reading norms (s = 0 and s = 3, configuration D and A),
target changes in the theorem norms (and +1, +2 variants), velocity norms, ratios ||dF|| / ||dO||, and the exact eps = 0
field map applied to the same direction (t1_eps0_exact formulas) for comparison.

usage: python -B t1_apply_direction.py DIRS.json OUT.json [index ...]
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, y0

import t1_maps as M

EG = 0.5772156649015329
E15 = math.exp(0.2)
ORD = {"theorem": {"v": 2, "p": 2, "q": 3, "lam": 2, "Pi": 1}, "plus1": {"v": 3, "p": 3, "q": 4, "lam": 3, "Pi": 2},
       "plus2": {"v": 4, "p": 4, "q": 5, "lam": 4, "Pi": 3}}


def hs(coef, s):
    """H^s norm from rfft/n coefficients of a real function (Nyquist dropped)."""
    L = len(coef)
    k = np.arange(L - 1).astype(float)
    w = (1 + k * k) ** (s / 2)
    c = coef[:L - 1]
    return float(math.sqrt(abs(c[0]) ** 2 * w[0] ** 2 + 2 * np.sum((np.abs(c[1:]) * w[1:]) ** 2)))


def grid_from_fourier(ks, cs, n):
    th = 2 * math.pi * np.arange(n) / n
    f = np.zeros(n, dtype=complex)
    for k, c in zip(ks, cs):
        if c != 0:
            f += c * np.exp(1j * k * th)
    return f


def eps0_fields(fPc, fQc):
    """Exact eps = 0 targets as rfft/n coefficient arrays (k >= 0) from the k >= 0 coefficients of real inputs."""
    out = {}
    ks = np.arange(len(fPc)).astype(float)
    kk = np.where(ks == 0, 1.0, ks)
    dv = np.where(ks == 0, -2.0, -2 * j0(2 * ks))
    dp = np.where(ks == 0, 0.0, 2 * j0(2 * ks) * (np.log(kk) + EG) - math.pi * y0(2 * ks))
    dq = np.where(ks == 0, -2 / E15, -np.sin(2 * ks) / kk / E15)
    dPi = -2 * E15 * np.cos(2 * ks)
    out["v"], out["p"], out["lam"] = dv * fPc, dp * fPc, dp * fPc
    out["q"], out["Pi"] = dq * fQc, dPi * fQc
    return out


def main(path, out, idx):
    D = json.load(open(path))
    res = {"source": path, "rows": []}
    entries = D["directions"] if "directions" in D else D["cases"]
    only = os.environ.get("T1_SECTORS")
    sel = idx if idx else list(range(len(entries)))
    for i in sel:
        e = entries[i]
        eps, K = float(e["eps"]), int(e["K"])
        for sec, rec in e["sectors"].items():
            if only and sec not in only:
                continue
            t0 = time.time()
            kP = rec["fP_fourier"]["k"]
            cP = np.array(rec["fP_fourier"]["re"]) + 1j * np.array(rec["fP_fourier"]["im"])
            cQ = np.array(rec["fQ_fourier"]["re"]) + 1j * np.array(rec["fQ_fourier"]["im"])
            kmax = int(max(abs(k) for k, c1, c2 in zip(kP, cP, cQ) if abs(c1) + abs(c2) > 0))
            n = 2 * kmax + 96
            n += n % 2
            fP = grid_from_fourier(kP, cP, n)
            fQ = grid_from_fourier(kP, cQ, n)
            imag_rel = float(max(np.max(np.abs(fP.imag)), np.max(np.abs(fQ.imag))) /
                             max(np.max(np.abs(fP.real)), np.max(np.abs(fQ.real))))
            sysm = M.T1System(eps, K, n, sec, custom=(fP.real[None, :], fQ.real[None, :], [("custom", sec, K)]))
            y, tau = sysm.y0.copy(), M.TAU0
            tau_c = -math.log(M.A0 + math.pi / 2)
            sol = solve_ivp(sysm.rhs, (tau, tau_c), y, method="DOP853", rtol=1e-12, atol=1e-14, t_eval=[tau_c])
            assert sol.success
            R = sysm.readings(tau_c, sol.y[:, -1])
            sol = solve_ivp(sysm.rhs, (M.TAU0, 40.0), sysm.y0.copy(), method="DOP853", rtol=1e-11, atol=1e-13,
                            t_eval=[40.0])
            assert sol.success
            F = sysm.fields(40.0, sol.y[:, -1])
            co = lambda x: np.fft.rfft(x) / n
            fPc, fQc = co(fP.real), co(fQ.real)
            vel = {f"H{s}": math.sqrt(hs(fPc, s) ** 2 + hs(fQc, s) ** 2) for s in (0, 1, 2, 3)}
            rd = {}
            for s in (0, 3):
                parts = {"OP": hs(R["OP"][0], s + 1), "OQ": hs(R["OQ"][0], s + 1), "Rc": hs(R["Rc"][0], s),
                         "Ra": hs(R["Ra"][0], s), "Lc": float(abs(R["Lc"][0]))}
                rd[f"s{s}"] = {"channels": parts,
                               "D": math.sqrt(sum(v * v for v in parts.values())),
                               "A": math.sqrt(parts["OP"] ** 2 + parts["OQ"] ** 2 + parts["Rc"] ** 2)}
            E0 = eps0_fields(fPc, fQc)
            fl = {}
            for var, orders in ORD.items():
                fl[var] = {}
                for Fn, o in orders.items():
                    val = hs(F[Fn][0], o)
                    fl[var][Fn] = {"norm": val, "per_unit_H3_velocity": val / vel["H3"],
                                   "ratio_to_D_readings_s3": val / rd["s3"]["D"],
                                   "eps0_map_norm": hs(E0[Fn], o)}
            row = {"index": i, "eps": eps, "K": K, "sector": sec, "n": n, "gain_reported_by_6B_s0": rec.get("gain"),
                   "describe_6B": rec.get("describe"), "imag_part_rel": imag_rel, "velocity_norms": vel,
                   "readings": rd, "gain_s0_D_mine": rd["s0"]["D"] / vel["H0"],
                   "gain_s3_D_mine_per_H3": rd["s3"]["D"] / vel["H3"], "fields": fl,
                   "constraint_defect": float(sysm.defect[0]), "wall_s": time.time() - t0}
            res["rows"].append(row)
            print(json.dumps({"i": i, "eps": eps, "K": K, "sec": sec, "gain6B": rec.get("gain"),
                              "gain_s0_mine": row["gain_s0_D_mine"], "gain_s3": row["gain_s3_D_mine_per_H3"],
                              "ratios_theorem": {k: round(v["ratio_to_D_readings_s3"], 4) for k, v in fl["theorem"].items()},
                              "wall": round(row["wall_s"], 1)}), flush=True)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
