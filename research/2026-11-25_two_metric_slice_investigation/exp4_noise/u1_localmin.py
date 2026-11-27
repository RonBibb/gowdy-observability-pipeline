"""Characterize the orbit-only stagnation point found by the U1 probe (O, amplitude 10, K=16).

Reruns the O start with seed 4 by Levenberg-Marquardt and keeps the final velocity. At that point it evaluates every
channel's whitened misfit (P, e^P Q at c, lambda(c) mean-zero part, lambda(c) mean, lambda(a)), then restarts M1 and
M2 from it.
usage: python -B u1_localmin.py OUT_JSON
"""
import json
import sys

import numpy as np

import u1_probe as P
from pipeline import GenericInverse, l2


def lm_from(f, arm, K=16, n=256, max_iter=120):
    c, fwd, data, Uth, state = P.context(K, n)
    K_data = min(K + 64, n // 2 - 1)
    gi = GenericInverse(P.BG, c, K, K_data, n, n, with_mean=True, base_velocity=f, row_P_c=fwd.P_c_obs)
    r, _ = P.misfit(fwd, gi, data, f, arm)
    H = gi.An[arm].T @ gi.An[arm]
    scale = float(np.linalg.norm(H, 2))
    mu = 1e-4 * scale
    status = "max_iter"
    for it in range(max_iter):
        A = gi.An[arm]
        g, H = A.T @ r, A.T @ A
        ok = False
        while mu <= 1e10 * scale:
            step = -np.linalg.solve(H + mu * np.eye(H.shape[0]), g)
            f_try = f + gi.expand(step)
            r_try, _ = P.misfit(fwd, gi, data, f_try, arm)
            if r_try is not None and np.linalg.norm(r_try) < np.linalg.norm(r):
                ok = True
                break
            mu *= 4.0
        if not ok:
            status = "stagnated"
            break
        f, r = f_try, r_try
        mu = max(mu / 3.0, 1e-16 * scale)
        if np.linalg.norm(r) < 1e-13 or l2(gi.expand(step)) < 1e-14:
            status = "converged"
            break
        gi = GenericInverse(P.BG, c, K, K_data, n, n, with_mean=True, base_velocity=f, row_P_c=fwd.P_c_obs)
    return f, float(np.linalg.norm(r)), status


def channel_misfits(f, K=16, n=256):
    c, fwd, data, Uth, state = P.context(K, n)
    gi = GenericInverse(P.BG, c, K, min(K + 64, n // 2 - 1), n, n, with_mean=True, row_P_c=fwd.P_c_obs)
    model = fwd(f)
    res = {k: model[k] - data[k] for k in ("P", "Q", "lam_c", "lam_a")}
    w = lambda x: gi._coeffs(x[None, :])[:, 0]
    lam_c = w(res["lam_c"])
    return {"orbit_P": float(np.linalg.norm(w(res["P"]))),
            "orbit_eP_Q": float(np.linalg.norm(w(np.exp(fwd.P_c_obs) * res["Q"]))),
            "lambda_c_mean_zero": float(np.linalg.norm(lam_c[1:])), "lambda_c_mean": float(abs(lam_c[0])),
            "lambda_a": float(np.linalg.norm(w(res["lam_a"]))),
            "data_norms": {"orbit_P": float(np.linalg.norm(w(data["P"]))),
                           "lambda_c": float(np.linalg.norm(w(data["lam_c"])))}}


if __name__ == "__main__":
    out = {}
    c, fwd, data, Uth, state = P.context(16, 256)
    f0 = P.start_vector({"start": "random", "K": 16, "amp": 10.0, "seed": 4}, 256, Uth, state)
    f_loc, res_loc, st = lm_from(f0, "O")
    out["orbit_only_stagnation"] = {"status": st, "residual": res_loc, "distance_to_truth": l2(f_loc),
                                    "velocity_norm_P_component": float(np.sqrt(np.mean(f_loc[0] ** 2))),
                                    "velocity_norm_Q_component": float(np.sqrt(np.mean(f_loc[1] ** 2))),
                                    "channel_misfits": channel_misfits(f_loc)}
    print(out, flush=True)
    for arm in ("M1", "M2"):
        f_end, r_end, st2 = lm_from(f_loc, arm)
        out[f"restart_{arm}_from_stagnation_point"] = {"status": st2, "final_residual": r_end,
                                                       "final_distance_to_truth": l2(f_end)}
        print(arm, out[f"restart_{arm}_from_stagnation_point"], flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
