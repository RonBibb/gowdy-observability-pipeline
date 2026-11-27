"""U1 validation on the Experiment 3 Ernst background (+ branch, d = pi/(16+(sqrt5-1)/2)).

1. My ErnstNode (from the TeX) against Experiment 3's ernst_background.Ernst at a and c.
2. My nonlinear solver with the lambda mean, from the exact Cauchy data at a, against the exact solution at c:
   P, Q, P_t, Q_t, lambda_theta(c) and Lambda(c) = mean lambda(c) - mean lambda(a).
3. My dense coordinate-frame Jacobian (GenericInverse, lambda mean included, momentum constraint imposed), with
   Experiment 3's weights, against Experiment 3's Bloch ladder minima.

usage: python -B u1_validate.py EXP3_DIR OUT_JSON
"""
import importlib.util
import json
import math
import sys
import time

import numpy as np

from ernst_bg import ErnstNode, golden_delay
from gowdy_core import evolve_with_mean, lambda_theta, theta_grid
from pipeline import GenericInverse

EXP3_LADDER = {  # ladder_plus_d16_rtol12_s0.json, sigma_min per channel set
    "M2": {8: 0.19071, 16: 0.120725, 32: 0.0743365, 64: 0.0352061, 128: 0.0254833, 256: 0.0181002},
    "M1": {8: 0.189698, 16: 0.11912, 32: 0.0717012, 64: 0.0292341, 128: 0.0205315, 256: 0.0128297},
    "O": {8: 0.188948, 16: 0.116284, 32: 0.0708476, 64: 0.0270889, 128: 0.0169469, 256: 0.00647248}}


def main(exp3_dir, out):
    spec = importlib.util.spec_from_file_location("exp3_ernst", exp3_dir + "/ernst_background.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    theirs = mod.Ernst()
    bg = ErnstNode()
    d = golden_delay(16)
    c = bg.a + d
    res = {"background": bg.describe(), "delay": d, "c": c}
    th = theta_grid(512)
    diffs = {}
    for t in (bg.a, c):
        mine, other = bg.fields(t, th), theirs.fields(t, th)
        diffs[f"t={t:.6f}"] = {key: float(np.max(np.abs(mine[key] - other[key]))) for key in ("P", "Pt", "Q", "Qt")}
    res["mine_vs_exp3_fields"] = diffs
    nl = []
    for n in (128, 256, 512):
        th = theta_grid(n)
        state, _ = bg.initial_state(th)
        t0 = time.time()
        term, mean_change, nfev = evolve_with_mean(state, bg.a, c, rtol=1e-12, atol=1e-13)
        ex = bg.fields(c, th)
        rec = {"n": n, "nfev": nfev, "wall_s": time.time() - t0,
               "max_err": {"P": float(np.max(np.abs(term[0] - ex["P"]))), "Pt": float(np.max(np.abs(term[1] - ex["Pt"]))),
                           "Q": float(np.max(np.abs(term[2] - ex["Q"]))), "Qt": float(np.max(np.abs(term[3] - ex["Qt"])))},
               "lambda_theta_err": float(np.max(np.abs(lambda_theta(term, c) - ex["lam_theta"]))),
               "Lambda_c": mean_change, "Lambda_c_exact": bg.lambda_mean_change(c),
               "spectral_tail": float(np.max(np.abs(np.fft.rfft(term[[0, 2]], axis=-1)[:, n // 3:])) / n)}
        rec["Lambda_err"] = abs(rec["Lambda_c"] - rec["Lambda_c_exact"])
        nl.append(rec)
        print(rec, flush=True)
    res["nonlinear_vs_exact"] = nl
    lad = []
    for K in (8, 16, 32, 64):
        n = 256
        t0 = time.time()
        gi = GenericInverse(bg, c, K, min(K + 64, n // 2 - 1), n, n, with_mean=True)
        rec = {"K": K, "n": n, "K_data": min(K + 64, n // 2 - 1), "wall_s": time.time() - t0}
        for arm in ("O", "M1", "M2"):
            rec[arm] = {"min_gain_exp3_weights": float(np.min(gi.energy_sv[arm])),
                        "exp3_ladder": EXP3_LADDER[arm][K],
                        "rel_diff": float(np.min(gi.energy_sv[arm]) / EXP3_LADDER[arm][K] - 1),
                        "A_blue": gi.amplification(arm)}
        lad.append(rec)
        print(rec, flush=True)
    res["ladder_vs_exp3"] = lad
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
