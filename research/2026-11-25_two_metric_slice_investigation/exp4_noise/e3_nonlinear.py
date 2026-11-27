"""E3: nonlinear noisy reconstructions (chord iteration) at matched noise, resolution and delay.

Each job: one placement, grid (N_sim, N_obs), bandwidth K, arm, noise level sigma, noise seed.
Truth, noise realization and forward data are shared across arms/K/sigma (matched comparison).
Results are appended to a JSONL file (resumable: finished job keys are skipped).

usage: python -B e3_nonlinear.py PLAN_NAME OUT_JSONL [workers]
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq

from gowdy_core import CircularLoop
from pipeline import Forward, LoopInverse, chord, l2, make_truth, noisy

TRUTH = {"K_t": 32, "p": 1.0, "seed": 2026}
_cache = {}


def placement_delay(bg, spec):
    if "d" in spec:
        return float(spec["d"])
    return brentq(lambda d: bg.connection_angle(bg.a + d)[0] - spec["psi"], 1e-6,
                  1.5 * spec["psi"] / bg.k0, xtol=1e-15)


def setup(job):
    key = (job["placement"], job["n_sim"], job["n_obs"], job["rtol"], job["atol"], job["eps"])
    if key not in _cache:
        bg = CircularLoop(a=job["a"])
        d = placement_delay(bg, job["spec"])
        c = bg.a + d
        fwd = Forward(bg, c, job["n_sim"], job["n_obs"], rtol=job["rtol"], atol=job["atol"])
        truth = make_truth(job["n_sim"], TRUTH["K_t"], TRUTH["p"], job["eps"], TRUTH["seed"])
        clean = fwd(truth)
        _cache[key] = (bg, c, fwd, truth, clean)
    bg, c, fwd, truth, clean = _cache[key]
    ikey = (job["placement"], job["K"], job["rtol"])
    if ikey not in _cache:
        _cache[ikey] = LoopInverse(bg, c, job["K"], rtol=job["rtol"])
    return bg, c, fwd, truth, clean, _cache[ikey]


def run(job):
    t0 = time.time()
    bg, c, fwd, truth, clean, inv = setup(job)
    eta = np.random.default_rng(1000 + job["seed"]).normal(size=(4, job["n_obs"]))
    sigma = job["sigma"]
    data = noisy(clean, eta, sigma, clean["P"])
    nfev0 = fwd.nfev
    f, hist = chord(fwd, inv, data, job["arm"], truth, max_iter=job.get("max_iter", 10))
    # Same noise through the linear estimator alone (paired linear prediction).
    noise_only = {"P": sigma * eta[0], "Q": sigma * np.exp(-clean["P"]) * eta[1],
                  "lam_c": sigma * eta[2], "lam_a": sigma * eta[3]}
    lin = inv.step(noise_only, job["arm"], fwd.chi_c_obs, fwd.P_c_obs, fwd.n_obs, fwd.n_sim)
    noise_rms = {k: float(np.sqrt(np.mean(v ** 2))) for k, v in noise_only.items()}
    ks = np.arange(job["K"] + 1)
    lam_spec = np.fft.rfft(noise_only["lam_c"])[:job["K"] + 1] / job["n_obs"]
    dlam = float(np.sqrt(2 * np.sum((ks * np.abs(lam_spec)) ** 2)))
    errs = [h["velocity_error"] for h in hist if h.get("velocity_error") is not None]
    out = {**{k: v for k, v in job.items() if k != "spec"}, "delay": c - bg.a,
           "truth_norm": l2(truth), "noise_rms": noise_rms,
           "noise_lambda_theta_rms_after_rule": dlam,
           "born_error": errs[1] if len(errs) > 1 else None,
           "final_error": errs[-1], "linear_prediction_same_noise": l2(lin),
           "iterations": hist, "nfev": fwd.nfev - nfev0, "wall_s": time.time() - t0}
    return out


def _wrapped(job):
    return {"job": job, "result": run(job)}


def job_key(job):
    return json.dumps({k: job[k] for k in sorted(job) if k != "spec"}, sort_keys=True)


def plans(name):
    base = {"a": 1.6, "rtol": 1e-12, "atol": 1e-13, "eps": 1e-2, "n_sim": 4096, "n_obs": 4096}
    S = {"placement": "short_d0.02", "spec": {"d": 0.02}}
    jobs = []
    if name == "smoke":
        for K in (128, 1600):
            for arm in ("O", "M1", "M2"):
                jobs.append({**base, **S, "K": K, "arm": arm, "sigma": 1e-8, "seed": 0})
    elif name == "sigma_scan":
        for K in (128, 1600):
            for arm in ("O", "M1", "M2"):
                jobs.append({**base, **S, "K": K, "arm": arm, "sigma": 0.0, "seed": 0})
                for sigma in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
                    for seed in range(8):
                        jobs.append({**base, **S, "K": K, "arm": arm, "sigma": sigma, "seed": seed})
    elif name == "K_scan":
        for K in (32, 64, 128, 152, 160, 256, 466, 480, 623, 640, 1024, 1574, 1600, 2047):
            for arm in ("O", "M1", "M2"):
                jobs.append({**base, **S, "K": K, "arm": arm, "sigma": 0.0, "seed": 0})
                for seed in range(8):
                    jobs.append({**base, **S, "K": K, "arm": arm, "sigma": 1e-8, "seed": seed})
    elif name == "N_scan":
        for n_obs in (1024, 2048, 4096, 8192):
            for arm in ("O", "M1", "M2"):
                for seed in range(4):
                    jobs.append({**base, **S, "n_sim": 8192, "n_obs": n_obs, "K": 500,
                                 "arm": arm, "sigma": 1e-8, "seed": seed})
    elif name == "eps_scan":
        for eps in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
            for arm in ("O", "M1", "M2"):
                for sigma in (0.0, 1e-8):
                    for seed in range(2):
                        if sigma == 0.0 and seed > 0:
                            continue
                        jobs.append({**base, **S, "eps": eps, "K": 128, "arm": arm,
                                     "sigma": sigma, "seed": seed})
    elif name == "refine":
        for n_sim, rtol, atol in ((4096, 1e-12, 1e-13), (8192, 1e-12, 1e-13), (4096, 1e-13, 1e-14)):
            for arm in ("O", "M1", "M2"):
                for seed in range(4):
                    jobs.append({**base, **S, "n_sim": n_sim, "rtol": rtol, "atol": atol, "K": 1600,
                                 "arm": arm, "sigma": 1e-8, "seed": seed})
    elif name == "resonance":
        places = [("psi_pi", {"psi": math.pi}),
                  ("psi_pi_times_1-1e-02", {"psi": math.pi * (1 - 1e-2)}),
                  ("psi_pi_times_1+1e-02", {"psi": math.pi * (1 + 1e-2)}),
                  ("psi_pi_times_1+1e-03", {"psi": math.pi * (1 + 1e-3)}),
                  ("psi_half_pi", {"psi": math.pi / 2})]
        for pname, spec in places:
            for K in (256, 1024):
                for arm in ("O", "M1", "M2"):
                    jobs.append({**base, "placement": pname, "spec": spec, "K": K, "arm": arm,
                                 "sigma": 0.0, "seed": 0})
                    for seed in range(4):
                        jobs.append({**base, "placement": pname, "spec": spec, "K": K, "arm": arm,
                                     "sigma": 1e-8, "seed": seed})
    elif name == "K2047_refine":
        # K = 2047 on N_sim = 4096 leaves no dealiasing margin for the background coupling; same noise on N_sim = 8192.
        for arm in ("O", "M1", "M2"):
            jobs.append({**base, **S, "n_sim": 8192, "n_obs": 4096, "K": 2047, "arm": arm, "sigma": 0.0, "seed": 0})
            for seed in range(8):
                jobs.append({**base, **S, "n_sim": 8192, "n_obs": 4096, "K": 2047, "arm": arm,
                             "sigma": 1e-8, "seed": seed})
    elif name == "resonance_lite":
        # Replaces the remainder of "resonance" (too slow at N=4096 for the long delays); smaller grids.
        places = [("psi_pi", {"psi": math.pi}),
                  ("psi_pi_times_1-1e-02", {"psi": math.pi * (1 - 1e-2)}),
                  ("psi_pi_times_1+1e-02", {"psi": math.pi * (1 + 1e-2)}),
                  ("psi_pi_times_1+1e-03", {"psi": math.pi * (1 + 1e-3)})]
        for pname, spec in places:
            for arm in ("O", "M1", "M2"):
                jobs.append({**base, "placement": pname, "spec": spec, "n_sim": 1024, "n_obs": 1024,
                             "K": 256, "arm": arm, "sigma": 0.0, "seed": 0})
                for seed in range(4):
                    jobs.append({**base, "placement": pname, "spec": spec, "n_sim": 1024, "n_obs": 1024,
                                 "K": 256, "arm": arm, "sigma": 1e-8, "seed": seed})
        for pname, spec in places[::2]:
            for arm in ("O", "M2"):
                jobs.append({**base, "placement": pname, "spec": spec, "n_sim": 2048, "n_obs": 2048,
                             "K": 1000, "arm": arm, "sigma": 0.0, "seed": 0})
                for seed in range(4):
                    jobs.append({**base, "placement": pname, "spec": spec, "n_sim": 2048, "n_obs": 2048,
                                 "K": 1000, "arm": arm, "sigma": 1e-8, "seed": seed})
    else:
        raise SystemExit(f"unknown plan {name}")
    return jobs


if __name__ == "__main__":
    plan, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    jobs = plans(plan)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            done.add(job_key(json.loads(line)["job"]))
    todo = [j for j in jobs if job_key(j) not in done]
    todo.sort(key=lambda j: (j["placement"], j["n_sim"], j["n_obs"], j["eps"], j["rtol"], j["atol"], j["K"]))
    print(f"{plan}: {len(jobs)} jobs, {len(todo)} to run", flush=True)

    with Pool(workers) as pool, open(out, "a") as fh:
        for rec in pool.imap(_wrapped, todo, chunksize=1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            r = rec["result"]
            print(f"K={r['K']} arm={r['arm']} sigma={r['sigma']:.0e} seed={r['seed']} "
                  f"born={r['born_error']:.3e} final={r['final_error']:.3e} "
                  f"lin={r['linear_prediction_same_noise']:.3e} wall={r['wall_s']:.1f}s", flush=True)
