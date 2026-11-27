"""Route 4 noise protocol on route 1's certified common background (a = 2, P = 1/5 + eps cos th, Q = eps sin th,
P_t = -1/4, Q_t = 0, d = pi/4), at eps = 1e-4 and 3e-4.

Same noise model, configurations, rules, same-draw linear prediction and ensemble test as noise_study.py (Ernst node).
Scaled to the background: the truth is v1's constrained random velocity shape (modes <= 32, spectrum (1+k^2)^-1/2,
seed 2026) with L2 norm 0.01 eps, so that it stays inside the eps-sized linear regime (the weak whitened gains are about
0.15 eps; a smoke test with 0.1 eps put the chord contraction near 0.7); the Tikhonov prior scale is
tau = (0.01 eps)/10 per L2-orthonormal coordinate. Forward map: v1 pipeline.Forward (DOP853,
rtol 1e-13, atol 1e-15; Jacobians rtol 1e-12, atol 1e-14); the background is evolved numerically. Fine-grid truth: v2 fixed-step GBS on 2 n_sim.
Mean anchor: dLambda(c) = d(mean lambda(c) - mean lambda(a)) (as for the Ernst node); route 1 normalizes the background
with lambda(a, 0) = 0, which gives the same information whenever the lambda(a) profile is measured (configuration D).

usage: python -B noise_route1.py EPS PLAN OUT_JSONL SUMMARY_JSON
"""
import json
import math
import os
import sys
import time

import numpy as np

from config_jacobian import CONFIG_BLOCKS, ConfigJacobian
from gowdy_core import d_theta, theta_grid       # v1
from pipeline import Forward, make_truth_frame, l2  # v1
from noise_study import predicted                  # exact sampling distribution helper
from route1_bg import Route1BG
import v2core

CONFIGS = tuple(CONFIG_BLOCKS)


class Setting:
    def __init__(self, bg, K, n_obs, n_sim):
        t0 = time.time()
        self.bg = bg
        self.K, self.n_obs, self.n_sim = K, n_obs, n_sim
        self.c = bg.a + math.pi / 4
        self.truth_norm = 0.01 * bg.eps
        self.tau = self.truth_norm / 10
        self.fwd = Forward(bg, self.c, n_sim, n_obs, rtol=1e-13, atol=1e-15, with_mean=True)
        state, _ = bg.initial_state(theta_grid(n_sim))
        Px, Qx = d_theta(np.stack([state[0], state[2]]), n_sim)
        Uth = np.stack([Px, np.exp(state[0]) * Qx])
        self.truth = make_truth_frame(n_sim, 32, 1.0, self.truth_norm, 2026, Uth)
        self.clean = {"v1": self.fwd(self.truth)}
        self.K_data = min(K + 64, n_obs // 2 - 1)
        self.cj0 = ConfigJacobian(bg, self.c, K, self.K_data, n_sim, n_obs, rtol=1e-12, atol=1e-14,
                                  row_P_c=self.fwd.P_c_obs)
        self.cjt = ConfigJacobian(bg, self.c, K, self.K_data, n_sim, n_obs, rtol=1e-12, atol=1e-14,
                                  base_velocity=self.truth, row_P_c=self.fwd.P_c_obs)
        self.u_true = self.cj0.coords(self.truth)
        self.truth_repr_err = l2(self.cj0.expand(self.u_true) - self.truth)
        self.A = {cf: self.cj0.matrix(cf) for cf in CONFIGS}
        self.Jt = {cf: self.cjt.matrix(cf) for cf in CONFIGS}
        self.pinv = {cf: np.linalg.pinv(self.A[cf]) for cf in CONFIGS}
        self.R_ls = {cf: np.linalg.solve(self.A[cf].T @ self.Jt[cf], self.A[cf].T) for cf in CONFIGS}
        self.sv = {cf: np.linalg.svd(self.A[cf], compute_uv=False) for cf in CONFIGS}
        self.tik_cache = {}
        self.build_s = time.time() - t0

    def fine_truth(self, factor=2):
        if "v2fine" not in self.clean:
            n_f = factor * self.n_sim
            f = v2core.resample(self.truth, n_f)
            st_a = v2core.with_velocity(self.bg.state(self.bg.a, n_f), f)
            st_c, Lam, info = v2core.evolve_nonlinear(st_a, self.bg.a, self.c, method="gbs")
            obs = v2core.observe(st_a, st_c, Lam, self.bg.a, self.c)
            s = n_f // self.n_obs
            self.clean["v2fine"] = {k: obs[k][::s] for k in ("P", "Q", "lam_c", "lam_a")}
            self.fine_info = {"n_fine": n_f, **info}
            self.fine_vs_v1 = {k: float(np.max(np.abs(self.clean["v2fine"][k] - self.clean["v1"][k])))
                               for k in ("P", "Q", "lam_c", "lam_a")}
        return self.clean["v2fine"]

    def data(self, source, sigma, eta):
        cl = self.clean[source] if source == "v1" else self.fine_truth()
        Pb = self.fwd.P_c_obs
        return {"P": cl["P"] + sigma * eta[0], "Q": cl["Q"] + sigma * np.exp(-Pb) * eta[1],
                "lam_c": cl["lam_c"] + sigma * eta[2], "lam_a": cl["lam_a"] + sigma * eta[3]}

    def whitened_noise(self, sigma, eta, cf):
        Pb = self.fwd.P_c_obs
        noise = {"P": sigma * eta[0], "Q": sigma * np.exp(-Pb) * eta[1], "lam_c": sigma * eta[2],
                 "lam_a": sigma * eta[3]}
        return self.cj0.vector(self.cj0.residual_blocks(noise), cf)

    def residual(self, data, u, cf):
        model = self.fwd(self.cj0.expand(u))
        res = {k: data[k] - model[k] for k in ("P", "Q", "lam_c", "lam_a")}
        return self.cj0.vector(self.cj0.residual_blocks(res), cf)

    def solve(self, data, cf, rule, alpha=0.0, max_iter=20, stall=0.3, tiny=1e-16):
        A = self.A[cf]
        G = self.pinv[cf] if rule == "LS" else None
        Minv = None if rule == "LS" else np.linalg.inv(A.T @ A + alpha * np.eye(A.shape[1]))
        u = np.zeros(A.shape[1])
        prev, hist, stop = None, [], "max_iter"
        cap = 100 * self.truth_norm
        for it in range(max_iter):
            if it > 0 and np.linalg.norm(u) > cap:
                stop = "out_of_range"
                break
            r = self.residual(data, u, cf)
            step = G @ r if rule == "LS" else Minv @ (A.T @ r - alpha * u)
            sn = float(np.linalg.norm(step))
            hist.append({"it": it, "res": float(np.linalg.norm(r)), "step": sn,
                         "err": float(np.linalg.norm(u - self.u_true))})
            if not np.isfinite(sn) or sn > 1e3 * cap:
                stop = "diverged"
                break
            u = u + step
            if sn < tiny or (prev is not None and it >= 2 and sn > stall * prev):
                stop = "floor" if sn >= tiny else "converged"
                break
            prev = sn
        return u, stop, hist

    def tik_noiseless(self, cf, alpha):
        key = (cf, alpha)
        if key not in self.tik_cache:
            u0, stop, hist = self.solve(self.clean["v1"], cf, "TIK", alpha, max_iter=40)
            R = np.linalg.solve(self.A[cf].T @ self.Jt[cf] + alpha * np.eye(self.A[cf].shape[1]), self.A[cf].T)
            self.tik_cache[key] = (u0, R, stop)
        return self.tik_cache[key]


def plans(name):
    jobs = []
    if name == "smoke":
        jobs.append({"K": 32, "n_obs": 256, "n_sim": 256, "sigma": 1e-11, "seed": 0, "rule": "LS", "truth": "v1"})
        jobs.append({"K": 32, "n_obs": 256, "n_sim": 256, "sigma": 1e-11, "seed": 0, "rule": "TIK", "truth": "v1"})
    elif name == "sigma":
        for sigma in (1e-12, 1e-11, 1e-10):
            for seed in range(16):
                for rule in (("LS", "TIK") if sigma >= 1e-11 and seed < 8 else ("LS",)):
                    jobs.append({"K": 32, "n_obs": 1024, "n_sim": 1024, "sigma": sigma, "seed": seed, "rule": rule,
                                 "truth": "v1"})
        for sigma in (1e-12, 1e-11):
            for seed in range(4):
                jobs.append({"K": 32, "n_obs": 1024, "n_sim": 1024, "sigma": sigma, "seed": seed, "rule": "LS",
                             "truth": "v2fine"})
    elif name == "KN":
        for K in (48, 64):
            for seed in range(8):
                jobs.append({"K": K, "n_obs": 1024, "n_sim": 1024, "sigma": 1e-11, "seed": seed, "rule": "LS",
                             "truth": "v1"})
        for n_obs in (256, 2048):
            for seed in range(8):
                jobs.append({"K": 32, "n_obs": n_obs, "n_sim": max(1024, n_obs), "sigma": 1e-11, "seed": seed,
                             "rule": "LS", "truth": "v1"})
    else:
        raise SystemExit(name)
    return jobs


def run(eps, plan, out, summary_path):
    bg = Route1BG(eps)
    jobs = plans(plan)
    done = set()
    if os.path.exists(out):
        done = {json.dumps(json.loads(l)["job"], sort_keys=True) for l in open(out)}
    settings = {}
    t0 = time.time()
    with open(out, "a") as fh:
        for job in jobs:
            if json.dumps(job, sort_keys=True) in done:
                continue
            key = (job["K"], job["n_obs"], job["n_sim"])
            if key not in settings:
                settings.clear()
                settings[key] = Setting(bg, *key)
                st = settings[key]
                print(json.dumps({"eps": eps, "setting": key, "build_s": st.build_s, "truth_repr_err": st.truth_repr_err,
                                  "sv_min": {cf: float(st.sv[cf][-1]) for cf in CONFIGS},
                                  "elapsed_s": time.time() - t0}), flush=True)
            st = settings[key]
            eta = np.random.default_rng(1000 + job["seed"]).normal(size=(4, job["n_obs"]))
            sigma = job["sigma"]
            data = st.data(job["truth"], sigma, eta)
            alpha = (sigma ** 2 / job["n_obs"]) / st.tau ** 2 if job["rule"] == "TIK" else 0.0
            per_cfg = {}
            for cf in CONFIGS:
                t1 = time.time()
                u, stop, hist = st.solve(data, cf, job["rule"], alpha)
                e_nl = u - st.u_true
                w = st.whitened_noise(sigma, eta, cf)
                if job["rule"] == "LS":
                    e_lin = st.R_ls[cf] @ w
                    bias = np.zeros_like(e_lin)
                    tik_stop = None
                else:
                    u0, R, tik_stop = st.tik_noiseless(cf, alpha)
                    bias = u0 - st.u_true
                    e_lin = bias + R @ w
                e_bg = st.pinv[cf] @ w
                per_cfg[cf] = {"stop": stop, "iterations": len(hist), "err_nl": float(np.linalg.norm(e_nl)),
                               "err_lin": float(np.linalg.norm(e_lin)),
                               "rel_vec_diff_nl_vs_lin": float(np.linalg.norm(e_nl - e_lin) / np.linalg.norm(e_lin)),
                               "err_lin_bg": float(np.linalg.norm(e_bg)),
                               "rel_vec_diff_nl_vs_lin_bg": float(np.linalg.norm(e_nl - e_bg) / np.linalg.norm(e_bg)),
                               "bias_norm": float(np.linalg.norm(bias)), "tik_noiseless_stop": tik_stop,
                               "final_residual": hist[-1]["res"] if hist else None, "wall_s": time.time() - t1}
                if job["truth"] == "v2fine" or (job["rule"] == "LS" and job["seed"] < 4):
                    per_cfg[cf]["e_nl_coords"] = [float(x) for x in e_nl]
            rec = {"job": job, "eps": eps, "alpha": alpha, "truth_norm": st.truth_norm, "results": per_cfg,
                   "fine_truth_vs_v1_max_abs": getattr(st, "fine_vs_v1", None) if job["truth"] == "v2fine" else None,
                   "fine_info": getattr(st, "fine_info", None) if job["truth"] == "v2fine" else None}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({"job": job, **{cf: [float("%.6e" % per_cfg[cf]["err_nl"]), per_cfg[cf]["stop"],
                                                  "%.2e" % per_cfg[cf]["rel_vec_diff_nl_vs_lin"]]
                                             for cf in CONFIGS}, "elapsed_s": round(time.time() - t0, 1)}),
                  flush=True)
            pkey = json.dumps([key, sigma, job["rule"]])
            summ = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
            if pkey not in summ:
                M = sum(1 for j in jobs if (j["K"], j["n_obs"], j["n_sim"]) == key and j["sigma"] == sigma
                        and j["rule"] == job["rule"] and j["truth"] == "v1")
                summ[pkey] = {"setting": {"K": key[0], "n_obs": key[1], "n_sim": key[2], "K_data": st.K_data},
                              "eps": eps, "truth_norm": st.truth_norm, "tau": st.tau,
                              "sigma": sigma, "rule": job["rule"], "alpha": alpha, "M_planned": M,
                              "rows_passed": {cf: st.cj0.rows_description(cf) for cf in CONFIGS}, "configs": {}}
                for cf in CONFIGS:
                    if job["rule"] == "LS":
                        R, bias = st.R_ls[cf], np.zeros(st.A[cf].shape[1])
                    else:
                        u0, R, _ = st.tik_noiseless(cf, alpha)
                        bias = u0 - st.u_true
                    summ[pkey]["configs"][cf] = {
                        **predicted(R, sigma, key[1], bias, max(M, 1)),
                        "whitened_sv_min_background": float(st.sv[cf][-1]),
                        "whitened_sv_3_smallest": [float(x) for x in st.sv[cf][-3:][::-1]],
                        "amplification_A_truthjac": float(np.linalg.norm(R, "fro")),
                        "pred_rms_bg_jacobian_v1_style": float(sigma / math.sqrt(key[1]) *
                                                               np.linalg.norm(st.pinv[cf]))}
                json.dump(summ, open(summary_path, "w"), indent=1)


if __name__ == "__main__":
    run(float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
