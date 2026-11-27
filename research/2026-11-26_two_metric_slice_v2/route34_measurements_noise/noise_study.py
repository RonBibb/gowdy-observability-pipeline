"""Route 4.2: noise on the Ernst node, per-draw linear prediction against nonlinear reconstruction, per configuration and
regularization rule.

Known exactly: the initial orbit position P(a), Q(a) (V(a) = 0) and the anchor mean lambda(a). Unknown: both initial
velocities (frame components f_P, f_Q), band |k| <= K, on the momentum-constraint subspace.
Measured on N_obs uniform samples, each with iid N(0, sigma^2) noise added to the measured POTENTIALS before any
differentiation: P(c); the transverse orbit channel e^{P_bg(c)} Q(c), i.e. noise sigma e^{-P_bg(c)} eta on Q(c) in the
background frame; lambda(c) (absolute, common anchor); lambda(a) (mean-zero part). A configuration uses only its own
row blocks (config_jacobian.CONFIG_BLOCKS). Differentiation of a noisy potential is the band-limited spectral rule, and
the whitened row of a derivative coefficient lambda_theta,k/(ik) is the potential coefficient lambda_k itself.

Truth: v1's constrained random velocity (modes <= 32, spectrum (1+k^2)^-1/2, L2 norm eps = 1e-2, seed 2026) on top of the
+ branch background. Truth data: v1 forward (DOP853 rtol 1e-12, n_sim) or the v2 forward (fixed-step GBS on 2 n_sim).

Rules:
  LS  : band-limited least squares, chord iteration u <- u + pinv(A) r with A the background Jacobian (v1 rule).
  TIK : Tikhonov / MAP with white prior of scale tau = 1e-3 per L2-orthonormal coordinate, alpha = (sigma^2/N_obs)/tau^2,
        frozen-Jacobian regularized Gauss-Newton u <- u + (A^T A + alpha I)^{-1}(A^T r - alpha u).
Linear predictions from the SAME draw w (whitened noise rows), J_t = Jacobian at the truth:
  LS  : e_lin = (A^T J_t)^{-1} A^T w                         (first-order expansion of the chord fixed point)
  TIK : e_lin = (u0 - u_true) + (A^T J_t + alpha I)^{-1} A^T w,  u0 = noiseless TIK solution (nonlinear)
  also e_lin_bg = pinv(A) w (v1's background-Jacobian prediction), for comparison.
Ensemble: predicted MS = |bias|^2 + (sigma^2/N_obs) ||R||_F^2; the sampling distribution of the empirical RMS over M draws
is the exact generalized chi-square, sampled by Monte Carlo from the singular values of R.

usage: python -B noise_study.py PLAN OUT_JSONL SUMMARY_JSON
"""
import json
import math
import os
import sys
import time

import numpy as np

from config_jacobian import CONFIG_BLOCKS, ConfigJacobian
from ernst_bg import ErnstNode, golden_delay      # v1 background (closed form), used by v1 Forward
from gowdy_core import d_theta, theta_grid        # v1
from pipeline import Forward, make_truth_frame, l2  # v1
import v2core

BG = ErnstNode()
CONFIGS = tuple(CONFIG_BLOCKS)
TAU = 1e-3
EPS = 1e-2


def utheta_a(n):
    state, _ = BG.initial_state(theta_grid(n))
    Px, Qx = d_theta(np.stack([state[0], state[2]]), n)
    return np.stack([Px, np.exp(state[0]) * Qx])


class Setting:
    def __init__(self, K, n_obs, n_sim, m=16):
        t0 = time.time()
        self.K, self.n_obs, self.n_sim = K, n_obs, n_sim
        self.c = BG.a + golden_delay(m)
        self.fwd = Forward(BG, self.c, n_sim, n_obs, rtol=1e-12, atol=1e-13, with_mean=True)
        self.truth = make_truth_frame(n_sim, 32, 1.0, EPS, 2026, utheta_a(n_sim))
        self.clean = {"v1": self.fwd(self.truth)}
        self.K_data = min(K + 64, n_obs // 2 - 1)
        self.cj0 = ConfigJacobian(BG, self.c, K, self.K_data, n_sim, n_obs, row_P_c=self.fwd.P_c_obs)
        self.cjt = ConfigJacobian(BG, self.c, K, self.K_data, n_sim, n_obs, base_velocity=self.truth,
                                  row_P_c=self.fwd.P_c_obs)
        self.u_true = self.cj0.coords(self.truth)
        self.truth_repr_err = l2(self.cj0.expand(self.u_true) - self.truth)
        self.A = {cf: self.cj0.matrix(cf) for cf in CONFIGS}
        self.Jt = {cf: self.cjt.matrix(cf) for cf in CONFIGS}
        self.pinv = {cf: np.linalg.pinv(self.A[cf]) for cf in CONFIGS}
        self.R_ls = {cf: np.linalg.solve(self.A[cf].T @ self.Jt[cf], self.A[cf].T) for cf in CONFIGS}
        self.tik_cache = {}
        self.build_s = time.time() - t0

    def fine_truth(self, factor=2):
        if "v2fine" not in self.clean:
            n_f = factor * self.n_sim
            bg2 = v2core.ErnstV2()
            f = v2core.resample(self.truth, n_f)
            st_a = v2core.with_velocity(bg2.state(bg2.a, n_f), f)
            st_c, Lam, info = v2core.evolve_nonlinear(st_a, bg2.a, self.c, method="gbs")
            obs = v2core.observe(st_a, st_c, Lam, bg2.a, self.c)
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

    def solve(self, data, cf, rule, alpha=0.0, max_iter=14, stall=0.3, tiny=1e-14, u_cap=1.0):
        A = self.A[cf]
        if rule == "LS":
            G = self.pinv[cf]
        else:
            Minv = np.linalg.inv(A.T @ A + alpha * np.eye(A.shape[1]))
        u = np.zeros(A.shape[1])
        prev, hist, stop = None, [], "max_iter"
        for it in range(max_iter):
            if it > 0 and np.linalg.norm(u) > u_cap:
                stop = "out_of_range"
                break
            r = self.residual(data, u, cf)
            step = G @ r if rule == "LS" else Minv @ (A.T @ r - alpha * u)
            sn = float(np.linalg.norm(step))
            hist.append({"it": it, "res": float(np.linalg.norm(r)), "step": sn,
                         "err": float(np.linalg.norm(u - self.u_true))})
            if not np.isfinite(sn) or sn > 1e3:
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
            u0, stop, hist = self.solve(self.clean["v1"], cf, "TIK", alpha, max_iter=30)
            R = np.linalg.solve(self.A[cf].T @ self.Jt[cf] + alpha * np.eye(self.A[cf].shape[1]), self.A[cf].T)
            self.tik_cache[key] = (u0, R, stop)
        return self.tik_cache[key]


def predicted(R, sigma, n_obs, bias, M, reps=20000, seed=99):
    """Predicted MS and the Monte Carlo sampling distribution of the empirical RMS over M draws."""
    U, s, _ = np.linalg.svd(R * (sigma / math.sqrt(n_obs)), full_matrices=False)
    b_par = U.T @ bias
    b_perp2 = max(float(bias @ bias - b_par @ b_par), 0.0)
    ms = float(bias @ bias + np.sum(s * s))
    rng = np.random.default_rng(seed)
    acc = np.zeros(reps)
    for _ in range(M):
        z = rng.standard_normal((reps, len(s)))
        acc += b_perp2 + np.sum((b_par[None, :] + s[None, :] * z) ** 2, axis=1)
    rms = np.sqrt(acc / M)
    q = np.quantile(rms, [0.0005, 0.005, 0.5, 0.995, 0.9995])
    return {"pred_rms": math.sqrt(ms), "pred_bias": float(np.linalg.norm(bias)),
            "pred_noise_rms": float(np.sqrt(np.sum(s * s))),
            "effective_dof": float(np.sum(s * s) ** 2 / np.sum(s ** 4)) if np.sum(s ** 4) > 0 else None,
            "rms_quantiles_0.05_0.5_50_99.5_99.95pct": [float(x) for x in q]}


def plans(name):
    jobs = []
    if name == "smoke":
        for rule in ("LS", "TIK"):
            jobs.append({"K": 32, "n_obs": 256, "n_sim": 256, "sigma": 1e-6, "seed": 0, "rule": rule, "truth": "v1"})
        jobs.append({"K": 32, "n_obs": 256, "n_sim": 256, "sigma": 1e-6, "seed": 0, "rule": "LS", "truth": "v2fine"})
    elif name == "sigma":
        for sigma in (1e-8, 1e-6, 1e-4):
            for seed in range(32):
                for rule in (("LS", "TIK") if sigma >= 1e-6 and seed < 16 else ("LS",)):
                    jobs.append({"K": 64, "n_obs": 1024, "n_sim": 1024, "sigma": sigma, "seed": seed, "rule": rule,
                                 "truth": "v1"})
        for sigma in (1e-8, 1e-6):
            for seed in range(8):
                jobs.append({"K": 64, "n_obs": 1024, "n_sim": 1024, "sigma": sigma, "seed": seed, "rule": "LS",
                             "truth": "v2fine"})
    elif name == "K":
        for K in (32, 128, 256):
            for seed in range(16):
                jobs.append({"K": K, "n_obs": 1024, "n_sim": 1024, "sigma": 1e-6, "seed": seed, "rule": "LS",
                             "truth": "v1"})
    elif name == "N":
        for n_obs in (256, 512, 2048, 4096):
            for seed in range(16):
                jobs.append({"K": 64, "n_obs": n_obs, "n_sim": max(1024, n_obs), "sigma": 1e-6, "seed": seed,
                             "rule": "LS", "truth": "v1"})
    elif name == "Nmore":
        # Added after the N scan: independent draws (seeds 16-47) at the two sample counts whose first 16 draws fell
        # outside the 99% interval (inside 99.9%).
        for n_obs in (512, 2048):
            for seed in range(16, 48):
                jobs.append({"K": 64, "n_obs": n_obs, "n_sim": max(1024, n_obs), "sigma": 1e-6, "seed": seed,
                             "rule": "LS", "truth": "v1"})
    elif name == "tik":
        for K in (32, 128):
            for seed in range(8):
                jobs.append({"K": K, "n_obs": 1024, "n_sim": 1024, "sigma": 1e-4, "seed": seed, "rule": "TIK",
                             "truth": "v1"})
        for n_obs in (256, 4096):
            for seed in range(8):
                jobs.append({"K": 64, "n_obs": n_obs, "n_sim": max(1024, n_obs), "sigma": 1e-4, "seed": seed,
                             "rule": "TIK", "truth": "v1"})
    else:
        raise SystemExit(name)
    return jobs


def run(plan, out, summary_path):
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
                settings[key] = Setting(*key)
                st = settings[key]
                print(json.dumps({"setting": key, "build_s": st.build_s, "truth_repr_err": st.truth_repr_err,
                                  "elapsed_s": time.time() - t0}), flush=True)
            st = settings[key]
            eta = np.random.default_rng(1000 + job["seed"]).normal(size=(4, job["n_obs"]))
            sigma = job["sigma"]
            data = st.data(job["truth"], sigma, eta)
            alpha = (sigma ** 2 / job["n_obs"]) / TAU ** 2 if job["rule"] == "TIK" else 0.0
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
            rec = {"job": job, "alpha": alpha, "results": per_cfg,
                   "fine_truth_vs_v1_max_abs": getattr(st, "fine_vs_v1", None) if job["truth"] == "v2fine" else None,
                   "fine_info": getattr(st, "fine_info", None) if job["truth"] == "v2fine" else None}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({"job": job, **{cf: [round(per_cfg[cf]["err_nl"], 14), per_cfg[cf]["stop"],
                                                  "%.2e" % per_cfg[cf]["rel_vec_diff_nl_vs_lin"]]
                                             for cf in CONFIGS}, "elapsed_s": round(time.time() - t0, 1)}),
                  flush=True)
            # predicted-ensemble records per setting, written once per (setting, sigma, rule)
            pkey = json.dumps([key, sigma, job["rule"]])
            summ = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
            if pkey not in summ:
                M = sum(1 for j in jobs if (j["K"], j["n_obs"], j["n_sim"]) == key and j["sigma"] == sigma
                        and j["rule"] == job["rule"] and j["truth"] == "v1")
                summ[pkey] = {"setting": {"K": key[0], "n_obs": key[1], "n_sim": key[2], "K_data": st.K_data},
                              "sigma": sigma, "rule": job["rule"], "alpha": alpha, "M_planned": M,
                              "rows_passed": {cf: st.cj0.rows_description(cf) for cf in CONFIGS},
                              "configs": {}}
                for cf in CONFIGS:
                    if job["rule"] == "LS":
                        R, bias = st.R_ls[cf], np.zeros(st.A[cf].shape[1])
                    else:
                        u0, R, _ = st.tik_noiseless(cf, alpha)
                        bias = u0 - st.u_true
                    summ[pkey]["configs"][cf] = {
                        **predicted(R, sigma, key[1], bias, max(M, 1)),
                        "whitened_sv_min_background": float(np.linalg.svd(st.A[cf], compute_uv=False)[-1]),
                        "pred_rms_bg_jacobian_v1_style": float(sigma / math.sqrt(key[1]) *
                                                               np.linalg.norm(st.pinv[cf]))}
                json.dump(summ, open(summary_path, "w"), indent=1)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3])
