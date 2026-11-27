"""Route 3.2: replay v1's stalled orbit-only candidate in every measurement configuration.

1. Rebuild the candidate with v1's own deterministic recipe (u1_localmin.lm_from: configuration O, random start of
   amplitude 10, seed 4, band K = 16, n = 256, Levenberg-Marquardt) and check it against the recorded residuals.
2. Save its velocity, then record a separate whitened residual for every measured quantity, and each configuration's
   total misfit, with v1's forward map (DOP853, n = 256) and with the v2 forward map (fixed-step GBS, n = 512), against
   both numerically evolved data and the exact Ernst data.
3. Restart Levenberg-Marquardt (v1 algorithm, configuration-specific rows) from the candidate, and from v1's original
   distant start, in every configuration O, A, B, C, D.

usage: python -B stalled_replay.py OUT_JSON SCRATCH_DIR
"""
import json
import math
import sys
import time

import numpy as np

from config_jacobian import CONFIG_BLOCKS, ConfigJacobian
import u1_localmin as UL          # v1, imported read-only (python -B)
import u1_probe as U              # v1
from pipeline import l2           # v1
import v2core

K, N = 16, 256
BLOCK_NAMES = ("P", "eQ", "lam_c_grad", "lam_c_mean", "lam_a_grad")


def blocks_at(fwd, cj, data, f):
    model = fwd(f)
    return cj.residual_blocks({k: model[k] - data[k] for k in ("P", "Q", "lam_c", "lam_a")})


def lm(f, config, max_iter=150):
    c, fwd, data, Uth, state = U.context(K, N)
    K_data = min(K + 64, N // 2 - 1)
    cj = ConfigJacobian(U.BG, c, K, K_data, N, N, base_velocity=f, row_P_c=fwd.P_c_obs)
    r = cj.vector(blocks_at(fwd, cj, data, f), config)
    A = cj.matrix(config)
    scale = float(np.linalg.norm(A.T @ A, 2))
    mu = 1e-4 * scale
    status, it = "max_iter", 0
    for it in range(1, max_iter + 1):
        A = cj.matrix(config)
        g, H = A.T @ r, A.T @ A
        ok = False
        while mu <= 1e10 * scale:
            step = -np.linalg.solve(H + mu * np.eye(H.shape[0]), g)
            f_try = f + cj.expand(step)
            try:
                r_try = cj.vector(blocks_at(fwd, cj, data, f_try), config)
            except Exception:
                r_try = None
            if r_try is not None and np.linalg.norm(r_try) < np.linalg.norm(r):
                ok = True
                break
            mu *= 4.0
        if not ok:
            status = "stagnated"
            break
        f, r = f_try, r_try
        mu = max(mu / 3.0, 1e-16 * scale)
        if np.linalg.norm(r) < 1e-13 or l2(cj.expand(step)) < 1e-14:
            status = "converged"
            break
        cj = ConfigJacobian(U.BG, c, K, K_data, N, N, base_velocity=f, row_P_c=fwd.P_c_obs)
    blocks = blocks_at(fwd, cj, data, f)
    return f, {"status": status, "iterations": it, "final_config_misfit": float(np.linalg.norm(r)),
               "final_distance_to_truth_L2": l2(f),
               "final_per_quantity": {b: float(np.linalg.norm(blocks[b])) for b in BLOCK_NAMES}}


def exact_data(bg_v2, a, c, n, nodes=48):
    th = v2core.theta(n)
    fc, fa = bg_v2.fields(c, th), bg_v2.fields(a, th)
    lam_th_c = -2 * c * (fc["Pt"] * fc["Pth"] + np.exp(2 * fc["P"]) * fc["Qt"] * fc["Qth"])
    lam_th_a = -2 * a * (fa["Pt"] * fa["Pth"] + np.exp(2 * fa["P"]) * fa["Qt"] * fa["Qth"])
    x, w = np.polynomial.legendre.leggauss(nodes)
    ts = a + (x + 1) * (c - a) / 2
    Lam = 0.0
    for ti, wi in zip(ts, w):
        F = bg_v2.fields(ti, th)
        dens = F["Pt"] ** 2 + F["Pth"] ** 2 + np.exp(2 * F["P"]) * (F["Qt"] ** 2 + F["Qth"] ** 2)
        Lam += -wi * (c - a) / 2 * ti * float(np.mean(dens))
    return {"P": fc["P"], "Q": fc["Q"], "lam_c": v2core.primitive_mean_zero(lam_th_c) + Lam,
            "lam_a": v2core.primitive_mean_zero(lam_th_a), "Lambda_c": Lam}


def v2_forward(bg_v2, f256, c, n_fine, H=None):
    a = bg_v2.a
    f = v2core.resample(f256, n_fine)
    st_a = v2core.with_velocity(bg_v2.state(a, n_fine), f)
    st_c, Lam, info = v2core.evolve_nonlinear(st_a, a, c, method="gbs", H=H)
    obs = v2core.observe(st_a, st_c, Lam, a, c)
    s = n_fine // N
    return {k: obs[k][::s] for k in ("P", "Q", "lam_c", "lam_a")}, info


def main(out, scratch):
    t0 = time.time()
    rec = {"recipe": "v1 u1_localmin: configuration O, start random amp 10 seed 4, K=16, n=256, LM",
           "configs": {k: list(v) for k, v in CONFIG_BLOCKS.items()}}
    c, fwd, data, Uth, state = U.context(K, N)
    f0 = U.start_vector({"start": "random", "K": 16, "amp": 10.0, "seed": 4}, N, Uth, state)
    f_loc, res_loc, st = UL.lm_from(f0, "O")
    cm = UL.channel_misfits(f_loc)
    recorded = {"residual": 0.002311995541888412, "lambda_c_mean": 13.317218731906081,
                "lambda_c_mean_zero": 0.09124973156416583, "orbit_P": 0.0016312657821470442,
                "orbit_eP_Q": 0.0016383819254703967, "lambda_a": 0.020146610013516173}
    now = {"residual": res_loc, **{k: cm[k] for k in ("lambda_c_mean", "lambda_c_mean_zero", "orbit_P",
                                                     "orbit_eP_Q", "lambda_a")}}
    rec["reproduction"] = {"status": st, "distance_to_truth_L2": l2(f_loc), "recorded_v1": recorded, "now": now,
                           "max_relative_difference": max(abs(now[k] / recorded[k] - 1) for k in recorded),
                           "wall_s": time.time() - t0}
    np.savez(f"{scratch}/stalled_candidate_velocity.npz", f=f_loc, f0=f0)
    rec["candidate_velocity_file"] = f"{scratch}/stalled_candidate_velocity.npz"
    rec["candidate_velocity_frame_coefficients"] = {
        "note": "real Fourier coefficients of f_P and f_Q (frame e_P, e_Q), k=0..16, rfft/n",
        "f_P": [[float(z.real), float(z.imag)] for z in np.fft.rfft(f_loc[0])[:17] / N],
        "f_Q": [[float(z.real), float(z.imag)] for z in np.fft.rfft(f_loc[1])[:17] / N]}
    print(json.dumps(rec["reproduction"]), flush=True)

    # Per-quantity residuals and configuration misfits at the candidate, v1 forward map (DOP853, n=256).
    K_data = min(K + 64, N // 2 - 1)
    cj = ConfigJacobian(U.BG, c, K, K_data, N, N, row_P_c=fwd.P_c_obs)
    blocks = blocks_at(fwd, cj, data, f_loc)
    datab = cj.residual_blocks({k: data[k] for k in ("P", "Q", "lam_c", "lam_a")})
    rec["per_quantity_residual_v1_forward"] = {b: float(np.linalg.norm(blocks[b])) for b in BLOCK_NAMES}
    rec["per_quantity_data_norm"] = {b: float(np.linalg.norm(datab[b])) for b in BLOCK_NAMES}
    rec["config_misfit_v1_forward"] = {cf: float(np.linalg.norm(cj.vector(blocks, cf))) for cf in CONFIG_BLOCKS}
    rec["rows_passed"] = {cf: cj.rows_description(cf) for cf in CONFIG_BLOCKS}
    rec["lam_a_mean_row_max_abs"] = cj.lam_a_mean_row_max
    sv = {cf: np.linalg.svd(cj.matrix(cf), compute_uv=False) for cf in CONFIG_BLOCKS}
    rec["background_whitened_smallest_sv"] = {cf: [float(x) for x in v[-3:][::-1]] for cf, v in sv.items()}
    print(json.dumps(rec["per_quantity_residual_v1_forward"]), json.dumps(rec["config_misfit_v1_forward"]), flush=True)

    # Independent forward map (v2 GBS, finer grid) and exact Ernst data.
    bg2 = v2core.ErnstV2()
    for n_fine in (512, 1024):
        t1 = time.time()
        model_c, info = v2_forward(bg2, f_loc, c, n_fine)
        truth_c, info0 = v2_forward(bg2, np.zeros((2, N)), c, n_fine)
        exact = exact_data(bg2, bg2.a, c, N)
        out_n = {"forward": info, "wall_s": None}
        for label, dat in (("vs_v2_evolved_truth", truth_c), ("vs_exact_ernst_data", exact)):
            res = {k: model_c[k] - dat[k] for k in ("P", "Q", "lam_c", "lam_a")}
            bl = cj.residual_blocks(res)
            out_n[label] = {"per_quantity": {b: float(np.linalg.norm(bl[b])) for b in BLOCK_NAMES},
                            "config_misfit": {cf: float(np.linalg.norm(cj.vector(bl, cf))) for cf in CONFIG_BLOCKS}}
        dd = {k: float(np.max(np.abs(truth_c[k] - exact[k]))) for k in ("P", "Q", "lam_c", "lam_a")}
        dv1 = {k: float(np.max(np.abs(truth_c[k] - data[k]))) for k in ("P", "Q", "lam_c", "lam_a")}
        out_n["truth_v2_minus_exact_max_abs"] = dd
        out_n["truth_v2_minus_v1_dop853_max_abs"] = dv1
        out_n["Lambda_c_exact_quadrature"] = exact["Lambda_c"]
        out_n["wall_s"] = time.time() - t1
        rec[f"independent_check_n{n_fine}"] = out_n
        print(n_fine, json.dumps(out_n)[:600], flush=True)

    # LM restarts per configuration.
    rec["lm_from_candidate"] = {}
    rec["lm_from_original_start"] = {}
    for cf in CONFIG_BLOCKS:
        t1 = time.time()
        _, r1 = lm(f_loc.copy(), cf)
        r1["wall_s"] = time.time() - t1
        rec["lm_from_candidate"][cf] = r1
        print("from candidate", cf, json.dumps(r1), flush=True)
        json.dump(rec, open(out, "w"), indent=1)
    for cf in CONFIG_BLOCKS:
        t1 = time.time()
        f_end, r2 = lm(f0.copy(), cf)
        r2["wall_s"] = time.time() - t1
        rec["lm_from_original_start"][cf] = r2
        if r2["status"] != "converged" or r2["final_distance_to_truth_L2"] > 1e-8:
            np.savez(f"{scratch}/stalled_{cf}_from_start.npz", f=f_end)
        print("from start", cf, json.dumps(r2), flush=True)
        json.dump(rec, open(out, "w"), indent=1)
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
