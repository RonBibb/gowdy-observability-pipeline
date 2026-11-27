"""V4: background-generic inverse (dense tangent-linear Jacobian, coordinate frame, no rotating-frame reduction)
checked on the circular loop against the modal inverse, plus noisy chord reconstructions with it.

usage: python -B v4_generic.py OUT_JSON [K] [K_data] [n]
"""
import json
import math
import sys
import time

import numpy as np

from gowdy_core import CircularLoop, CoordinateFrame, theta_grid
from pipeline import Forward, GenericInverse, LoopInverse, chord, l2, make_truth, noisy


def main(out, K=160, K_data=200, n=1024, d=0.02, sigma=1e-8, seeds=4, eps=1e-2):
    loop = CircularLoop()
    bgc = CoordinateFrame(loop)
    c = loop.a + d
    t0 = time.time()
    gen = GenericInverse(bgc, c, K, K_data, n, n)
    t_build = time.time() - t0
    modal = LoopInverse(loop, c, K)
    from gowdy_core import whitened_matrices
    ks = np.arange(K + 1)
    W = whitened_matrices(ks, modal.rows["Z"], modal.rows["lam_theta_c"], modal.rows["lam_theta_a"])
    rec = {"background": bgc.describe(), "delay": d, "K": K, "K_data": K_data, "n_sim": n, "n_obs": n,
           "build_wall_s": t_build, "arms": {}}
    for arm in ("O", "M1", "M2"):
        G = modal.G[arm]
        mult = np.where(ks == 0, 1.0, 2.0)
        A_modal = math.sqrt(float(np.sum(mult * np.sum(np.abs(G) ** 2, axis=(1, 2)))))
        sv_modal = []
        for k in ks:
            A = W[arm][k] if k > 0 else W[arm][0][:2, :1]
            s = np.linalg.svd(A, compute_uv=False)
            sv_modal.extend([s[-1]] * (1 if k == 0 else 2))
        rec["arms"][arm] = {"A_generic": gen.amplification(arm), "A_modal_rotating_band": A_modal,
                            "smallest_whitened_sv_generic": [float(x) for x in np.sort(gen.sv[arm])[:6]],
                            "smallest_whitened_sv_modal": [float(x) for x in np.sort(sv_modal)[:6]]}
    # Noisy chord reconstructions with the generic inverse (truth = the E3 truth, expressed in e_P, e_Q).
    fwd = Forward(bgc, c, n, n, rtol=1e-12, atol=1e-13)
    th = theta_grid(n)
    _, chi_a = loop.initial_state(th)
    f_rot = make_truth(n, 32, 1.0, eps, 2026)
    truth = np.stack([np.cos(chi_a) * f_rot[0] - np.sin(chi_a) * f_rot[1],
                      np.sin(chi_a) * f_rot[0] + np.cos(chi_a) * f_rot[1]])
    clean = fwd(truth)
    runs = []
    for arm in ("O", "M1", "M2"):
        for seed in range(seeds):
            eta = np.random.default_rng(1000 + seed).normal(size=(4, n))
            data = noisy(clean, eta, sigma, clean["P"])
            f, hist = chord(fwd, gen, data, arm, truth)
            noise_only = {"P": sigma * eta[0], "Q": sigma * np.exp(-clean["P"]) * eta[1],
                          "lam_c": sigma * eta[2], "lam_a": sigma * eta[3]}
            lin = gen.step(noise_only, arm, fwd.chi_c_obs, fwd.P_c_obs, n, n)
            runs.append({"arm": arm, "seed": seed, "sigma": sigma, "final_error": l2(f - truth),
                         "born_error": hist[1]["velocity_error"], "linear_prediction_same_noise": l2(lin),
                         "closed_form_rms": sigma * gen.amplification(arm) / math.sqrt(n),
                         "stopped": hist[-1].get("stopped")})
            print(runs[-1], flush=True)
    rec["chord_runs"] = runs
    json.dump(rec, open(out, "w"), indent=1)
    for arm, v in rec["arms"].items():
        print(arm, v)


if __name__ == "__main__":
    args = [int(x) for x in sys.argv[2:]]
    main(sys.argv[1], *args)
