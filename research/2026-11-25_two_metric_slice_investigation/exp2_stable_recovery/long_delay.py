"""Adverse control: the placement with accumulated frame rotation pi (full_metric_holonomy.tex 332-366).

a=4, k0=4, R(a)=0.32, R_t(a)=0.  The delay d_pi solves int_a^{a+d} k0 cosh R dt = pi (own mpmath Newton on the
GBS background).  Observation: orbit fields at c, metric gradient at c, and the initial metric gradient
(normalized as delta lambda_theta(a)/a = -2<f,U_theta(a)>).
(1) exact gains (mpmath) at resonant probes |sin(k d_pi)| small; ratio gain/|sin(k d_pi)|, weak vector;
(2) the same mechanism off the placement: d = d_pi(1+eps), float64 RK4 over the most resonant modes;
(3) a float64 coordinate (P,Q) cross-check of one probe.
"""
import json
import math
import platform
import sys
import time

import mpmath as mp
import numpy as np

import coord_spectral as cs
import frame_mp as fm

A, K0, R0 = "4.0", 4, "0.32"


def find_delay():
    d = mp.mpf("0.76")
    for _ in range(30):
        bg = fm.background(A, d, K0, R0, macro=60, depth=12)
        F = bg["W"] - mp.pi
        step = F / (K0 * mp.cosh(bg["R"]))
        d -= step
        if abs(step) < mp.mpf(10) ** (-(mp.mp.dps - 5)):
            break
    bg = fm.background(A, d, K0, R0, macro=120, depth=12)
    return d, bg


def mp_probe(d, k):
    macro = int(math.ceil(float(k) * float(d) * 0.7)) + 6
    res = fm.forward_transfer(A, d, k, K0, R0, macro=macro, depth=10)
    obs = fm.observation_matrices(res, A, k, K0, initial_row_R0=R0)
    M = obs["both_full_metrics"]
    s = fm.sv2(M)
    v = fm.min_right_vector(M)
    so = fm.sv2(obs["orbit"])
    return {"k": k, "macro": macro, "free_phase_|sin(k d)|": mp.nstr(abs(mp.sin(k * d)), 10),
            "both_full_metrics_gain": mp.nstr(s[1], 12), "orbit_only_gain": mp.nstr(so[1], 12),
            "gain_over_|sin(kd)|": mp.nstr(s[1] / abs(mp.sin(k * d)), 10),
            "weak_vector_abs_(e_R,e_Phi)": [mp.nstr(abs(v[0]), 10), mp.nstr(abs(v[1]), 10)],
            "terminal_metric_row_on_e_R": mp.nstr(abs(obs["metric_row"][0, 0]), 8),
            "terminal_metric_row_on_e_Phi": mp.nstr(abs(obs["metric_row"][0, 1]), 8),
            "gbs_change": mp.nstr(res["gbs_last_column_change"], 3)}


def rk4_gains(a, d, ks, n):
    ks = np.asarray(ks, float)
    c = a + d
    h = d / n
    z = np.zeros((ks.size, 2, 2), complex)
    zt = np.zeros((ks.size, 2, 2), complex)
    zt[:, 0, 0] = zt[:, 1, 1] = 1.0

    def f(t, R, Rt, z, zt):
        w = K0 * math.cosh(R)
        sh = math.sinh(R)
        Jz = np.stack((-z[:, 1, :], z[:, 0, :]), axis=1)
        pot = np.array([(K0 * sh) ** 2, -Rt * Rt])[None, :, None]
        acc = -zt / t - (ks**2 + w * w)[:, None, None] * z + 2j * ks[:, None, None] * w * Jz - pot * z
        return Rt, -Rt / t - K0 * K0 * sh * math.cosh(R), zt, acc

    R, Rt, t = float(R0), 0.0, a
    for _ in range(n):
        a1 = f(t, R, Rt, z, zt)
        a2 = f(t + h / 2, R + h / 2 * a1[0], Rt + h / 2 * a1[1], z + h / 2 * a1[2], zt + h / 2 * a1[3])
        a3 = f(t + h / 2, R + h / 2 * a2[0], Rt + h / 2 * a2[1], z + h / 2 * a2[2], zt + h / 2 * a2[3])
        a4 = f(t + h, R + h * a3[0], Rt + h * a3[1], z + h * a3[2], zt + h * a3[3])
        R += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        Rt += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
        z = z + h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
        zt = zt + h / 6 * (a1[3] + 2 * a2[3] + 2 * a3[3] + a4[3])
        t += h
    nw = math.sqrt(c / a)
    s_c, w_c = K0 * math.sinh(R), K0 * math.cosh(R)
    orbit = nw * np.sqrt(1 + ks**2)[:, None, None] * z
    row = -2 * nw * (s_c * zt[:, 1, :] + Rt * (1j * ks[:, None] * z[:, 0, :] - w_c * z[:, 1, :]))
    init = np.zeros((ks.size, 1, 2), complex)
    init[:, 0, 1] = -2 * K0 * math.sinh(float(R0))
    full = np.concatenate((orbit, row[:, None, :], init), axis=1)
    return np.linalg.svd(full, compute_uv=False)[:, -1], R


def off_placement(d_pi):
    rows = []
    for eps in (0.0, 1e-3, -1e-3, 1e-2, -1e-2):
        d = float(d_pi) * (1 + eps)
        ks = np.arange(64, 1025)
        phase = np.abs(np.sin(ks * d))
        sel = ks[np.argsort(phase)[:16]]
        n = int(math.ceil(1024 * d / 0.025))
        g1, Rc = rk4_gains(4.0, d, sel, n)
        g2, _ = rk4_gains(4.0, d, sel, 2 * n)
        ph = np.abs(np.sin(sel * d))
        W = float(fm.background(A, mp.mpf(d), K0, R0, macro=80, depth=10)["W"])
        rows.append({"relative_delay_offset": eps, "delay": d, "W_minus_pi": W - math.pi,
                     "modes": [int(k) for k in sel], "|sin(kd)|": [float(x) for x in ph],
                     "both_full_metrics_gain": [float(x) for x in g2],
                     "min_gain": float(g2.min()), "min_|sin(kd)|": float(ph.min()),
                     "max_gain_over_|sin(kd)|": float(np.max(g2 / ph)),
                     "rk4_refinement_change": float(np.max(np.abs(g2 - g1)))})
        print("off", eps, rows[-1]["min_gain"], rows[-1]["min_|sin(kd)|"], file=sys.stderr, flush=True)
    return rows


def coordinate_crosscheck(d, k, N=4096):
    a = 4.0
    out = cs.observe_mode(a, float(d), k, K0, float(R0), N=N, rtol=1e-11)
    M = out["matrix"]
    init = np.array([[0.0, -2 * K0 * math.sinh(float(R0))]], complex)
    full = np.vstack((M, init))
    return {"k": k, "N": N, "rtol": 1e-11, "both_full_metrics_gain": cs.singular_values(full)[1],
            "orbit_only_gain": cs.singular_values(M[:2])[1], "leakage": out["leakage_relative"],
            "terminal_R": out["R_c"], "nfev": out["nfev"]}


if __name__ == "__main__":
    mp.mp.dps = 30
    t0 = time.time()
    d, bg = find_delay()
    out = {"platform": platform.platform(), "a": A, "k0": K0, "R_a": R0, "dps": mp.mp.dps,
           "delay_pi": mp.nstr(d, 25), "W_at_delay": mp.nstr(bg["W"], 25), "terminal_R": mp.nstr(bg["R"], 20),
           "paper_delay": 0.7672845304404081, "paper_terminal_R": -0.29363475290310076}
    probes = []
    for left, right in ((64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096)):
        best = min(range(left, right), key=lambda kk: abs(mp.sin(kk * d)))
        probes.append(best)
    out["probe_modes"] = probes
    out["probes"] = []
    for k in probes:
        out["probes"].append(mp_probe(d, k))
        print("probe", out["probes"][-1], file=sys.stderr, flush=True)
    out["off_placement"] = off_placement(d)
    out["coordinate_crosscheck"] = coordinate_crosscheck(d, 434)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout, indent=2)
    print()
