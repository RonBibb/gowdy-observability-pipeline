"""Fits and pre-registered checks for U1 (Ernst background). usage: python -B u1_fit.py SUBFOLDER OUT_JSON"""
import json
import math
import os
import sys

import numpy as np

from fit_laws import bootstrap_slope, converged, load_jsonl, ols

ARMS = ("O", "M1", "M2")
EXP3 = {"M2": {32: 0.0743365, 64: 0.0352061, 128: 0.0254833, 256: 0.0181002},
        "M1": {32: 0.0717012, 64: 0.0292341, 128: 0.0205315, 256: 0.0128297},
        "O": {32: 0.0708476, 64: 0.0270889, 128: 0.0169469, 256: 0.00647248}}


def main(sub, out):
    sig = load_jsonl(os.path.join(sub, "u1_sigma_scan.jsonl"))
    Ks = load_jsonl(os.path.join(sub, "u1_K_scan.jsonl"))
    Ns = load_jsonl(os.path.join(sub, "u1_N_scan.jsonl"))
    eps = load_jsonl(os.path.join(sub, "u1_eps_scan.jsonl"))
    res = {}
    # Exact amplification A(K) per arm (closed form recorded in each job), N = 1024 jobs.
    amp = {arm: {} for arm in ARMS}
    for r in sig + Ks:
        if r["sigma"] > 0 and r["n_obs"] == 1024 and r["m"] == 16:
            amp[r["arm"]][r["K"]] = r["closed_form_rms"] / r["sigma"] * math.sqrt(r["n_obs"])
    res["A_blue"] = {arm: {str(k): v for k, v in sorted(amp[arm].items())} for arm in ARMS}
    betas = {}
    for arm in ARMS:
        kk = sorted(k for k in amp[arm] if k >= 64)
        if len(kk) >= 2:
            s, se, _ = ols(np.log(kk), np.log([amp[arm][k] for k in kk]))
            betas[arm] = {"beta_64_384": s, "ols_se": se, "Ks": kk,
                          "local": [float(math.log(amp[arm][b] / amp[arm][a]) / math.log(b / a)) for a, b in zip(kk, kk[1:])]}
    res["beta_exact"] = betas
    res["ratios_exact"] = {str(k): {"O/M2": amp["O"][k] / amp["M2"][k], "O/M1": amp["O"][k] / amp["M1"][k],
                                    "M1/M2": amp["M1"][k] / amp["M2"][k]} for k in sorted(amp["M2"]) if k in amp["O"]}
    # Nonlinear RMS at sigma = 1e-8 per K.
    nl = {}
    for arm in ARMS:
        for K in sorted({r["K"] for r in sig + Ks}):
            sel = [r for r in sig + Ks if r["arm"] == arm and r["K"] == K and r["sigma"] == 1e-8 and r["n_obs"] == 1024]
            if sel:
                nl.setdefault(str(K), {})[arm] = float(np.sqrt(np.mean([r["final_error"] ** 2 for r in sel])))
    res["nonlinear_rms_sigma1e-8"] = nl
    # N1: settled M1/M2 runs within 5% of the paired linear prediction.
    n1 = {}
    for arm in ARMS:
        rat = [r["final_error"] / r["linear_prediction_same_noise"] for r in sig + Ks + Ns
               if r["arm"] == arm and r["sigma"] > 0 and converged(r)]
        n1[arm] = {"n": len(rat), "frac_within_5pct": float(np.mean(np.abs(np.array(rat) - 1) <= 0.05)) if rat else None,
                   "median": float(np.median(rat)) if rat else None, "min": float(min(rat)) if rat else None,
                   "max": float(max(rat)) if rat else None}
    res["N1_paired_linear"] = n1
    # N2: sigma exponent and N exponent.
    alpha = {}
    for arm in ARMS:
        for K in (64, 256):
            pts = [(r["seed"], math.log(r["sigma"]), math.log(r["final_error"])) for r in sig
                   if r["arm"] == arm and r["K"] == K and r["sigma"] > 0 and converged(r)]
            alpha[f"K={K}/{arm}"] = bootstrap_slope(pts) if len(pts) > 4 else None
    res["alpha"] = alpha
    gamma = {}
    for arm in ARMS:
        pts = [(r["seed"], math.log(r["n_obs"]), math.log(r["final_error"])) for r in Ns if r["arm"] == arm and converged(r)]
        gamma[arm] = bootstrap_slope(pts) if len(pts) > 4 else None
    res["gamma"] = gamma
    # K exponent from the nonlinear runs (sigma = 1e-8, K >= 64).
    bnl = {}
    for arm in ARMS:
        pts = [(r["seed"], math.log(r["K"]), math.log(r["final_error"])) for r in sig + Ks
               if r["arm"] == arm and r["sigma"] == 1e-8 and r["K"] >= 64 and r["n_obs"] == 1024 and converged(r)]
        bnl[arm] = bootstrap_slope(pts) if len(pts) > 4 else None
    res["beta_nonlinear"] = bnl
    # Born bias.
    born = {}
    for arm in ARMS:
        pts = [(r["eps"], r["born_error"]) for r in eps if r["arm"] == arm and r["sigma"] == 0.0]
        pts += [(r["eps"], r["born_error"]) for r in sig if r["arm"] == arm and r["sigma"] == 0.0 and r["K"] == 64]
        pts = sorted(set(pts))
        if len(pts) >= 2:
            s, se, ic = ols(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]))
            born[arm] = {"exponent": s, "ols_se": se, "prefactor": math.exp(ic), "points": pts}
    res["born_bias"] = born
    # Probe.
    probe = load_jsonl(os.path.join(sub, "u1_probe.jsonl")) + load_jsonl(os.path.join(sub, "u1_probe_ext.jsonl")) \
        + load_jsonl(os.path.join(sub, "u1_probe_K32.jsonl"))

    def cls(r):
        if r.get("status") == "time_limit":
            return "time_limit"
        if r["final_res"] is None or r["final_res"] > 1e-11:
            return "failed"
        if r["final_err"] <= 1e-8:
            return "identified"
        if r["final_err"] >= 1e-5:
            return "distinct"
        return "unresolved"
    table = {}
    for r in probe:
        k = f"K={r['K']}/{r['arm']}/{r['start']}/amp={r['amp']}"
        t = table.setdefault(k, {"n": 0, "identified": 0, "distinct": 0, "unresolved": 0, "failed": 0,
                                 "time_limit": 0, "max_final_res": 0.0, "max_final_err": 0.0, "max_iterations": 0})
        t["n"] += 1
        t[cls(r)] += 1
        if r.get("status") != "time_limit":
            t["max_final_res"] = max(t["max_final_res"], r["final_res"] if r["final_res"] is not None else float("inf"))
            t["max_final_err"] = max(t["max_final_err"], r["final_err"])
            t["max_iterations"] = max(t["max_iterations"], r["iterations"])
    res["probe"] = table
    res["probe_totals"] = {c: sum(cls(r) == c for r in probe)
                           for c in ("identified", "distinct", "unresolved", "failed", "time_limit")}
    basin = {}
    for arm in ARMS:
        for K in (16, 32):
            sel = [r for r in probe if r["arm"] == arm and r["K"] == K and r["start"] == "random"]
            if not sel:
                continue
            amps = sorted({r["amp"] for r in sel})
            ok = [a for a in amps if all(cls(r) == "identified" for r in sel if r["amp"] <= a)]
            basin[f"K={K}/{arm}"] = {"largest_amp_all_identified": max(ok) if ok else None, "amps_tested": amps,
                                     "first_failure_amp": min([a for a in amps if a not in ok], default=None)}
    res["basin"] = basin
    import glob
    L = []
    for path in sorted(glob.glob(os.path.join(sub, "u1_ladder*.json"))):
        L += json.load(open(path))
    L.sort(key=lambda x: x["K"])
    if L:
        res["ladder_vs_exp3"] = [{"K": x["K"], **{arm: {"mine": x[arm]["smallest_gains_exp3_weights"][0],
                                                         "exp3": EXP3[arm].get(x["K"])} for arm in ARMS}} for x in L]
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("A_blue", "beta_exact", "ratios_exact", "N1_paired_linear", "probe_totals",
                                          "basin")}, indent=None)[:3000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
