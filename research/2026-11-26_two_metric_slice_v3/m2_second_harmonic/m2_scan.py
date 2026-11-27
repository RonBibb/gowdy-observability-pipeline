"""Route M2: minimum gains of configurations A and D on the two-harmonic background at d = pi/4 and pi/2.

usage: python -B m2_scan.py EPS K n OUT_JSON R1,R2,...   (R = eta/eps; env M2_RTOL, default 1e-12)
One integration per eta with outputs at c = a + pi/4 and a + pi/2. For each output: the three smallest admissible
singular values of A and D (route 1's s = 0 norms, as in v2 wave 4), and for D its weakest direction: mass fractions
by component and parity, mass above |k| > K/2, angular profile, and the channel norms of its residual reading.
Background diagnostics at c: mean lambda_theta(c) (propagated momentum constraint), min_theta |U_theta(c)|
(frame norm (P_th, e^P Q_th)), and the max transverse slope e^P |Q_th(c)|. Checkpoints OUT_JSON after every eta.
"""
import json
import math
import os
import sys
import time

import numpy as np

from m2_tangent import CONFIGS, M2Tangent, gains

A0 = 2.0
DELAYS = {"quarter": math.pi / 4, "half": math.pi / 2}


def direction_summary(prob, x, A, rows):
    w = np.abs(x) ** 2
    w = w / w.sum()
    lab = prob.labels
    fr = {}
    for comp in ("P", "Q"):
        for par in ("even", "odd"):
            fr[f"{comp}_{par}"] = float(sum(w[i] for i, (c, k) in enumerate(lab)
                                            if c == comp and ((k % 2 == 0) == (par == "even"))))
    hi = float(sum(w[i] for i, (c, k) in enumerate(lab) if abs(k) > prob.J // 2))
    nf = 1024
    thf = 2 * math.pi * np.arange(nf) / nf
    E = np.exp(1j * np.outer(np.array([k for _, k in lab]), thf))
    fP = (x[:, None] * E)[[c == "P" for c, _ in lab]].sum(axis=0)
    fQ = (x[:, None] * E)[[c == "Q" for c, _ in lab]].sum(axis=0)
    dens = np.abs(fP) ** 2 + np.abs(fQ) ** 2
    dens = dens / dens.sum()

    def near(points, r=0.2):
        dist = np.min([np.abs(np.angle(np.exp(1j * (thf - p0)))) for p0 in points], axis=0)
        return float(dens[dist <= r].sum())
    bins = dens.reshape(32, nf // 32).sum(axis=1)
    pk = int(np.argmax(dens))
    # residual reading by channel
    res = {}
    off = 0
    for ch in CONFIGS["D"]:
        blk = rows[ch].T
        r_ = blk @ x
        res[ch] = float(np.linalg.norm(r_))
        off += blk.shape[0]
    return {"fractions": fr, "mass_above_K_over_2": hi,
            "mass_near_pm_pi_over_2": near([math.pi / 2, -math.pi / 2]),
            "mass_near_pi_over_4_mod_pi_over_2": near([math.pi / 4, 3 * math.pi / 4, -math.pi / 4, -3 * math.pi / 4]),
            "mass_near_0_pi": near([0.0, math.pi]),
            "angular_mass_32_bins": [float(b) for b in bins], "peak_theta": float(thf[pk]),
            "residual_by_channel": res,
            "vector_re": [float(v) for v in x.real], "vector_im": [float(v) for v in x.imag]}


def background_diag(prob, c, y):
    P, Pt, Q, Qt, Pth, Qth = prob.background(c, y)
    lam_th = -2 * c * (Pt * Pth + np.exp(2 * P) * Qt * Qth)
    # spectral interpolation of the frame tangent to a fine grid
    nf = 8192
    def interp(f):
        F = np.fft.rfft(f)
        return np.fft.irfft(F, n=nf) * (nf / prob.n)
    Pf, Pthf, Qthf = interp(P), interp(Pth), interp(Qth)
    Uth = np.sqrt(Pthf ** 2 + np.exp(2 * Pf) * Qthf ** 2)
    i = int(np.argmin(Uth))
    return {"mean_lambda_theta_c": float(np.mean(lam_th)), "scale_lambda_theta_c": float(np.max(np.abs(lam_th))),
            "min_abs_U_theta_c": float(Uth[i]), "argmin_theta": float(2 * math.pi * i / nf),
            "max_transverse_slope_c": float(np.max(np.exp(Pf) * np.abs(Qthf))),
            "background_top_mode": float(np.max(np.abs(np.fft.rfft(np.stack([P, Q]), axis=-1)[:, -8:])) / prob.n)}


def main(eps, K, n, out, ratios):
    t0 = time.time()
    rtol = float(os.environ.get("M2_RTOL", "1e-12"))
    rec = {"eps": eps, "K": K, "n": n, "rtol": rtol, "atol": 1e-14, "a": A0, "delays": DELAYS, "runs": []}
    if os.path.exists(out):
        old = json.load(open(out))
        if old.get("eps") == eps and old.get("K") == K and old.get("n") == n and old.get("rtol") == rtol:
            rec["runs"] = old["runs"]
    done = {round(r["eta_over_eps"], 12) for r in rec["runs"]}
    stop_at = float(os.environ.get("M2_STOP_AT_EPOCH", "inf"))
    last_wall = 0.0
    for R in ratios:
        if round(R, 12) in done:
            continue
        if time.time() + 1.1 * last_wall > stop_at:
            rec["stopped_before"] = R
            json.dump(rec, open(out + ".tmp", "w"), indent=1)
            os.replace(out + ".tmp", out)
            print(json.dumps({"stopped_before_eta_over_eps": R}), flush=True)
            break
        t1 = time.time()
        eta = R * eps
        prob = M2Tangent(eps, eta, K, n)
        run = {"eta_over_eps": R, "eta": eta, "momentum_mean_a": prob.momentum_mean_a,
               "defect_norm": float(np.linalg.norm(prob.defect)), "out": {}}
        names = sorted(DELAYS, key=DELAYS.get)
        for (c, y), name in zip(prob.integrate([A0 + DELAYS[k] for k in names], rtol=rtol), names):
            rows, tail = prob.observe(c, y)
            o = {"d": DELAYS[name], "c": c, "tail": tail, "background": background_diag(prob, c, y)}
            sA, _, _ = gains(prob, rows, "A")
            sD, xD, AD = gains(prob, rows, "D")
            o["A"] = [float(v) for v in sA]
            o["D"] = [float(v) for v in sD]
            o["D_over_eps"] = float(sD[0] / eps)
            o["D_over_eps2"] = float(sD[0] / eps ** 2)
            o["D_weakest"] = direction_summary(prob, xD, AD, rows)
            run["out"][name] = o
        run["nfev"] = prob.nfev
        run["wall_s"] = time.time() - t1
        last_wall = run["wall_s"]
        rec["runs"].append(run)
        rec["wall_s_total"] = time.time() - t0
        json.dump(rec, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)
        print(json.dumps({"eps": eps, "K": K, "eta_over_eps": R,
                          "D_half": run["out"]["half"]["D"][0], "D_half_over_eps2": run["out"]["half"]["D_over_eps2"],
                          "D_quarter_over_eps": run["out"]["quarter"]["D_over_eps"],
                          "wall_s": run["wall_s"]}), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(float(a[1]), int(a[2]), int(a[3]), a[4], [float(r) for r in a[5].split(",")])
