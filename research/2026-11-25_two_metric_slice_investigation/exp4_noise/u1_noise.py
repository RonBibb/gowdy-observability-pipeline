"""U1: the Experiment 4 noise protocol on Experiment 3's Ernst background (+ branch, common initial node).

Observation (Experiment 3 definitions): P, Q, lambda at c = a + d and lambda at a, initial orbit P(a), Q(a) known,
common initial anchor of the lambda mean (so the mean of lambda(c) is a datum), constraint int cos(k0 th) Q_t(a) = 0.
Arms: O = P, Q at c; M1 = O + lambda(c) (mean included); M2 = M1 + lambda(a) (mean-zero part; mean anchored).
Noise, differentiation rule, BLUE weights and chord iteration as in pipeline.py; the inverse is the dense
background-generic GenericInverse (coordinate frame, tangent-linear Jacobian), with the lambda-mean channel.
Truth: + branch plus a constrained random perturbation (modes <= 32, spectrum (1+k^2)^-1/2, L2 norm eps).

usage: python -B u1_noise.py PLAN OUT [workers]   (PLAN: ladder | sigma_scan | K_scan | N_scan | eps_scan)
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from ernst_bg import ErnstNode, golden_delay
from gowdy_core import d_theta, theta_grid
from pipeline import Forward, GenericInverse, chord, l2, make_truth_frame, noisy

BG = ErnstNode()
_cache = {}


def utheta_a(n):
    state, _ = BG.initial_state(theta_grid(n))
    Px, Qx = d_theta(np.stack([state[0], state[2]]), n)
    return np.stack([Px, np.exp(state[0]) * Qx])


def setup(job):
    c = BG.a + golden_delay(job["m"])
    key = (job["m"], job["n_sim"], job["n_obs"], job["eps"])
    if key not in _cache:
        fwd = Forward(BG, c, job["n_sim"], job["n_obs"], rtol=1e-12, atol=1e-13, with_mean=True)
        truth = make_truth_frame(job["n_sim"], 32, 1.0, job["eps"], 2026, utheta_a(job["n_sim"]))
        _cache[key] = (fwd, truth, fwd(truth))
    ikey = (job["m"], job["n_sim"], job["n_obs"], job["K"])
    if ikey not in _cache:
        K_data = min(job["K"] + 64, job["n_obs"] // 2 - 1)
        _cache[ikey] = GenericInverse(BG, c, job["K"], K_data, job["n_sim"], job["n_obs"], with_mean=True)
    return c, _cache[key], _cache[ikey]


def run(job):
    t0 = time.time()
    c, (fwd, truth, clean), gi = setup(job)
    eta = np.random.default_rng(1000 + job["seed"]).normal(size=(4, job["n_obs"]))
    sigma = job["sigma"]
    data = noisy(clean, eta, sigma, clean["P"])
    n0 = fwd.nfev
    f, hist = chord(fwd, gi, data, job["arm"], truth, max_iter=12)
    noise_only = {"P": sigma * eta[0], "Q": sigma * np.exp(-clean["P"]) * eta[1],
                  "lam_c": sigma * eta[2], "lam_a": sigma * eta[3]}
    lin = gi.step(noise_only, job["arm"], fwd.chi_c_obs, fwd.P_c_obs, fwd.n_obs, fwd.n_sim)
    errs = [h["velocity_error"] for h in hist if h.get("velocity_error") is not None]
    return {"job": job, "result": {**job, "delay": c - BG.a, "truth_norm": l2(truth),
            "noise_rms": {k: float(np.sqrt(np.mean(v ** 2))) for k, v in noise_only.items()},
            "born_error": errs[1] if len(errs) > 1 else None, "final_error": errs[-1],
            "linear_prediction_same_noise": l2(lin),
            "closed_form_rms": sigma * gi.amplification(job["arm"]) / math.sqrt(job["n_obs"]),
            "iterations": hist, "nfev": fwd.nfev - n0, "wall_s": time.time() - t0}}


def ladder(out, Ks=(32, 64, 128, 256, 384), m=16, n=1024):
    c = BG.a + golden_delay(m)
    recs = []
    for K in Ks:
        t0 = time.time()
        gi = GenericInverse(BG, c, K, min(K + 64, n // 2 - 1), n, n, with_mean=True)
        rec = {"m": m, "delay": c - BG.a, "K": K, "n": n, "K_data": min(K + 64, n // 2 - 1), "wall_s": time.time() - t0}
        for arm in ("O", "M1", "M2"):
            rec[arm] = {"A_blue": gi.amplification(arm),
                        "smallest_gains_exp3_weights": [float(x) for x in np.sort(gi.energy_sv[arm])[:6]],
                        "smallest_whitened_sv": [float(x) for x in np.sort(gi.sv[arm])[:6]]}
        recs.append(rec)
        print(json.dumps({k: rec[k] for k in ("K", "wall_s")}),
              {a: (round(rec[a]["A_blue"], 1), rec[a]["smallest_gains_exp3_weights"][0]) for a in ("O", "M1", "M2")},
              flush=True)
        with open(out, "w") as fh:
            json.dump(recs, fh, indent=1)


def plans(name):
    base = {"m": 16, "eps": 1e-2, "n_sim": 1024, "n_obs": 1024}
    jobs = []
    arms = ("O", "M1", "M2")
    if name == "sigma_scan":
        for K in (64, 256):
            for arm in arms:
                jobs.append({**base, "K": K, "arm": arm, "sigma": 0.0, "seed": 0})
                for sigma in (1e-10, 1e-8, 1e-6, 1e-4):
                    for seed in range(4):
                        jobs.append({**base, "K": K, "arm": arm, "sigma": sigma, "seed": seed})
    elif name == "K_scan":
        for K in (32, 128, 384):
            for arm in arms:
                jobs.append({**base, "K": K, "arm": arm, "sigma": 0.0, "seed": 0})
                for seed in range(4):
                    jobs.append({**base, "K": K, "arm": arm, "sigma": 1e-8, "seed": seed})
    elif name == "N_scan":
        for n_obs in (256, 512, 1024, 2048):
            for arm in arms:
                for seed in range(4):
                    jobs.append({**base, "n_sim": 2048, "n_obs": n_obs, "K": 64, "arm": arm, "sigma": 1e-8, "seed": seed})
    elif name == "eps_scan":
        for eps in (3e-3, 1e-2, 3e-2):
            for arm in arms:
                jobs.append({**base, "eps": eps, "K": 64, "arm": arm, "sigma": 0.0, "seed": 0})
    elif name == "dprime":
        for K in (64, 256):
            for arm in arms:
                jobs.append({**base, "m": 48, "K": K, "arm": arm, "sigma": 0.0, "seed": 0})
                for seed in range(4):
                    jobs.append({**base, "m": 48, "K": K, "arm": arm, "sigma": 1e-8, "seed": seed})
    else:
        raise SystemExit(name)
    return jobs


def key(job):
    return json.dumps(job, sort_keys=True)


if __name__ == "__main__":
    plan, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if plan == "ladder":
        ladder(out, Ks=tuple(int(x) for x in sys.argv[3:]) or (32, 64, 128, 256, 384))
        raise SystemExit(0)
    jobs = plans(plan)
    done = set()
    if os.path.exists(out):
        done = {key(json.loads(l)["job"]) for l in open(out)}
    todo = [j for j in jobs if key(j) not in done]
    todo.sort(key=lambda j: (j["m"], j["n_sim"], j["n_obs"], j["eps"], j["K"], j["arm"]))
    print(f"{plan}: {len(jobs)} jobs, {len(todo)} to run", flush=True)
    with Pool(workers) as pool, open(out, "a") as fh:
        for rec in pool.imap(run, todo, chunksize=1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            r = rec["result"]
            print(f"K={r['K']} N={r['n_obs']} {r['arm']} sigma={r['sigma']:.0e} seed={r['seed']} born={r['born_error']:.3e} "
                  f"final={r['final_error']:.3e} lin={r['linear_prediction_same_noise']:.3e} "
                  f"closed={r['closed_form_rms']:.3e} stop={r['iterations'][-1].get('stopped')} wall={r['wall_s']:.1f}s",
                  flush=True)
