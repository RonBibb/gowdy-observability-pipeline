"""U1 global-uniqueness probe on Experiment 3's Ernst background (+ branch, node, d = pi/(16+(sqrt5-1)/2)).

Noiseless data y = F(v_true) from my own nonlinear solver (v_true = the + branch velocity; unknown = velocity offset
f in the frame (e_P, e_Q), band |k| <= K, momentum-constraint subspace). From distant starts f_0 = A * v_dir the
inversion is a Levenberg-Marquardt iteration on the whitened data misfit, with the dense Jacobian rebuilt at every
accepted iterate (GenericInverse linearized at the current velocity). Starts: random constrained band-limited unit
directions (deterministic seeds) at several amplitudes, plus structured starts: the - branch velocity, the
time-reversed velocity, zero velocity, and a +-scaled copy of the - branch offset.

usage: python -B u1_probe.py PLAN OUT [workers]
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
from pipeline import Forward, GenericInverse, l2, make_truth_frame

BG = ErnstNode()
_cache = {}


def context(K, n, m=16):
    key = (K, n, m)
    if key not in _cache:
        c = BG.a + golden_delay(m)
        fwd = Forward(BG, c, n, n, rtol=1e-12, atol=1e-13, with_mean=True)
        data = fwd(np.zeros((2, n)))
        state, _ = BG.initial_state(theta_grid(n))
        Px, Qx = d_theta(np.stack([state[0], state[2]]), n)
        _cache[key] = (c, fwd, data, np.stack([Px, np.exp(state[0]) * Qx]), state)
    return _cache[key]


def start_vector(job, n, Uth, state):
    th = theta_grid(n)
    kind = job["start"]
    if kind == "random":
        v = make_truth_frame(n, job["K"], 0.0, 1.0, 7000 + job["seed"], Uth)   # flat spectrum, unit L2
        return job["amp"] * v
    if kind == "minus_branch":
        other = ErnstNode(g=-BG.g)
        st2, _ = other.initial_state(th)
        f = np.stack([st2[1] - state[1], np.exp(state[0]) * (st2[3] - state[3])])
        return job["amp"] * f
    if kind == "time_reversed":
        return job["amp"] * np.stack([-2.0 * state[1], -2.0 * np.exp(state[0]) * state[3]])
    if kind == "zero_velocity":
        return job["amp"] * np.stack([-state[1], -np.exp(state[0]) * state[3]])
    raise ValueError(kind)


def misfit(fwd, gi, data, f, arm):
    try:
        model = fwd(f)
    except Exception as exc:     # solver failure for a wild iterate
        return None, str(exc)[:80]
    res = {k: model[k] - data[k] for k in ("P", "Q", "lam_c", "lam_a")}
    return gi.whitened(res, arm, fwd.P_c_obs), None


class TimeLimit(BaseException):
    """BaseException, so the generic solver-failure handler in misfit() cannot swallow it."""


def _alarm(signum, frame):
    raise TimeLimit()


def run(job):
    """Wall-clock limited (job["time_limit"] s, default 150): an iterate whose solves become too stiff is reported
    as a time-limited start, not as a collision."""
    import signal
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(job.get("time_limit", 150)))
    try:
        return _run(job)
    except TimeLimit:
        return {"job": job, "result": {**job, "status": "time_limit", "final_res": None, "final_err": None,
                "start_err": None, "start_res": None, "iterations": None, "history": [],
                "wall_s": float(job.get("time_limit", 150))}}
    finally:
        signal.alarm(0)


def _run(job):
    t0 = time.time()
    K, n, arm = job["K"], job["n"], job["arm"]
    c, fwd, data, Uth, state = context(K, n, job.get("m", 16))
    K_data = min(K + 64, n // 2 - 1)
    f = start_vector(job, n, Uth, state)
    # Project the start onto the band and the constraint (structured starts already lie in the band).
    gi = GenericInverse(BG, c, K, K_data, n, n, with_mean=True, base_velocity=f, row_P_c=fwd.P_c_obs)
    r, fail = misfit(fwd, gi, data, f, arm)
    hist = [{"it": 0, "res": float(np.linalg.norm(r)) if r is not None else None, "err": l2(f), "mu": None}]
    status = "max_iter"
    if r is None:
        status = "solver_failure_at_start"
    else:
        H0 = gi.An[arm].T @ gi.An[arm]
        scale = float(np.linalg.norm(H0, 2))
        mu = 1e-4 * scale
        for it in range(1, job.get("max_iter", 80) + 1):
            A = gi.An[arm]
            g = A.T @ r
            H = A.T @ A
            accepted = False
            while mu <= 1e10 * scale:
                step = -np.linalg.solve(H + mu * np.eye(H.shape[0]), g)
                f_try = f + gi.expand(step)
                if l2(f_try) > job.get("f_cap", 20.0):
                    mu *= 4.0
                    continue
                r_try, fail = misfit(fwd, gi, data, f_try, arm)
                if r_try is not None and np.linalg.norm(r_try) < np.linalg.norm(r):
                    accepted = True
                    break
                mu *= 4.0
            if not accepted:
                status = "stagnated"
                break
            f, r = f_try, r_try
            mu = max(mu / 3.0, 1e-16 * scale)
            hist.append({"it": it, "res": float(np.linalg.norm(r)), "err": l2(f), "mu": mu / scale,
                         "step": l2(gi.expand(step))})
            if np.linalg.norm(r) < job.get("res_tol", 1e-13) or l2(gi.expand(step)) < job.get("step_tol", 1e-14):
                status = "converged"
                break
            gi = GenericInverse(BG, c, K, K_data, n, n, with_mean=True, base_velocity=f, row_P_c=fwd.P_c_obs)
    sv = np.linalg.svd(gi.An[arm], compute_uv=False)
    return {"job": job, "result": {**job, "status": status, "final_res": hist[-1]["res"], "final_err": l2(f),
            "start_err": hist[0]["err"], "start_res": hist[0]["res"], "iterations": len(hist) - 1,
            "smallest_whitened_sv_at_end": float(sv[-1]), "data_norm": float(np.linalg.norm(
                gi.whitened({k: data[k] for k in ("P", "Q", "lam_c", "lam_a")}, arm, fwd.P_c_obs))),
            "history": hist, "wall_s": time.time() - t0}}


def plans(name):
    jobs = []
    if name == "calibrate":
        for arm in ("M2", "O"):
            for amp in (1e-6, 1e-3):
                for seed in range(2):
                    jobs.append({"K": 16, "n": 256, "arm": arm, "start": "random", "amp": amp, "seed": seed})
    elif name == "probe":
        for arm in ("M2", "M1", "O"):
            for amp in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
                for seed in range(6):
                    jobs.append({"K": 16, "n": 256, "arm": arm, "start": "random", "amp": amp, "seed": seed})
            for kind, amps in (("minus_branch", (1.0, 3.0, -1.0)), ("time_reversed", (1.0,)), ("zero_velocity", (1.0,))):
                for amp in amps:
                    jobs.append({"K": 16, "n": 256, "arm": arm, "start": kind, "amp": amp, "seed": 0})
    elif name == "probe_ext":
        # Added after every probe start (amplitudes <= 3) was identified: look for the edge of the basin.
        # Amplitude 30 was cut to 3 seeds for M1 and O and given a wall-clock limit after it proved very slow.
        for arm in ("M2", "M1", "O"):
            for amp in (10.0, 30.0):
                for seed in range(6 if (arm == "M2" or amp == 10.0) else 3):
                    job = {"K": 16, "n": 256, "arm": arm, "start": "random", "amp": amp, "seed": seed,
                           "f_cap": 200.0, "max_iter": 120}
                    if amp == 30.0:
                        job["time_limit"] = 150
                    jobs.append(job)
    elif name == "probe_K32":
        for amp in (0.1, 0.3, 1.0, 3.0):
            for seed in range(3):
                jobs.append({"K": 32, "n": 256, "arm": "M2", "start": "random", "amp": amp, "seed": seed})
        jobs.append({"K": 32, "n": 256, "arm": "M2", "start": "minus_branch", "amp": 1.0, "seed": 0})
    else:
        raise SystemExit(name)
    return jobs


def key(job):
    return json.dumps(job, sort_keys=True)


if __name__ == "__main__":
    plan, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    jobs = plans(plan)
    done = {key(json.loads(l)["job"]) for l in open(out)} if os.path.exists(out) else set()
    todo = [j for j in jobs if key(j) not in done]
    print(f"{plan}: {len(jobs)} jobs, {len(todo)} to run", flush=True)
    with Pool(workers) as pool, open(out, "a") as fh:
        for rec in pool.imap_unordered(run, todo, chunksize=1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            r = rec["result"]
            fmt = lambda x: "None" if x is None else f"{x:.2e}"
            print(f"{r['arm']} {r['start']} amp={r['amp']} seed={r['seed']} K={r['K']}: {r['status']} it={r['iterations']} "
                  f"res {fmt(r['start_res'])}->{fmt(r['final_res'])} err {fmt(r['start_err'])}->{fmt(r['final_err'])} "
                  f"wall={r['wall_s']:.1f}s", flush=True)
