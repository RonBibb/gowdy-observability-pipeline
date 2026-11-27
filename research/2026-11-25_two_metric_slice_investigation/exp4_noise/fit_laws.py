"""Fits and pre-registered checks for Experiment 4.

usage: python -B fit_laws.py SUBFOLDER TRANSFER_DIR OUT_JSON
"""
import glob
import json
import math
import os
import sys

import numpy as np

ARMS = ("O", "M1", "M2")
RNG = np.random.default_rng(424242)


def ols(x, y):
    X = np.vstack([np.ones_like(x), x]).T
    coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    n = len(x)
    resid = y - X @ coef
    s2 = float(resid @ resid) / max(n - 2, 1)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[1]), float(math.sqrt(cov[1, 1])), float(coef[0])


def multi_ols(X, y):
    X1 = np.hstack([np.ones((len(y), 1)), X])
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return coef


def amplification_exponents(tdir, e1):
    out = {}
    for name in e1:
        rec = {}
        for arm in ARMS:
            path = os.path.join(tdir, f"transfers_{name}_{arm}_A2blue.npy")
            A = np.sqrt(np.load(path))
            kmax = len(A) - 1
            wins = [(256, 1024), (512, 2048), (1024, 4096), (256, 4096)]
            if kmax >= 8192:
                wins += [(1024, 8192), (2048, 8192)]
            r = {}
            for lo, hi in wins:
                Ks = np.unique(np.round(np.logspace(math.log10(lo), math.log10(hi), 41)).astype(int))
                slope, se, _ = ols(np.log(Ks), np.log(A[Ks]))
                local = np.diff(np.log(A[Ks])) / np.diff(np.log(Ks))
                r[f"{lo}-{hi}"] = {"beta": slope, "ols_se": se, "local_slope_min": float(local.min()),
                                   "local_slope_max": float(local.max())}
            r["C_at_Kmax_over_K^1.5"] = float(A[kmax] / kmax ** 1.5)
            rec[arm] = r
        out[name] = rec
    return out


def floor_candidates(psi):
    return {"min_abs_sin_cos_psi": min(abs(math.sin(psi)), abs(math.cos(psi))),
            "abs_sin_psi": abs(math.sin(psi)), "half_abs_sin_2psi": abs(math.sin(2 * psi)) / 2,
            "abs_psi_minus_nearest_multiple_of_pi": abs(psi - math.pi * round(psi / math.pi))}


def floor_table(tdir, e1):
    """High-frequency floor of each arm versus candidate principal-symbol formulas, every placement."""
    rows = []
    for name, r in e1.items():
        m = r["meta"]
        row = {"placement": name, "a": m["a"], "initial_radial_velocity": m["initial_radial_velocity"],
               "psi": m["psi"], "psi_over_pi": m["psi_over_pi"], "terminal_radius": m["terminal_radius"],
               "two_k0_abs_sinh_Rc": 2 * m["winding"] * abs(math.sinh(m["terminal_radius"])),
               "candidates": floor_candidates(m["psi"])}
        for arm in ARMS:
            g = np.load(os.path.join(tdir, f"transfers_{name}_{arm}_gains.npy"))
            row[f"F_{arm}_k1024_4096"] = float(np.min(g[1024:4097]))
            row[f"F_{arm}_k128_up"] = float(np.min(g[128:]))
            row[f"argF_{arm}_k128_up"] = int(np.argmin(g[128:]) + 128)
            row[f"F_{arm}_all_k_ge_1"] = float(np.min(g[1:]))
        rows.append(row)
    return rows


def resonance_floor(tdir, e1):
    rows = [x for x in floor_table(tdir, e1)
            if x["placement"].startswith("psi_pi") and x["a"] == 1.6 and x["initial_radial_velocity"] == 0.0]
    for x in rows:
        x["delta"] = x["psi_over_pi"] - 1.0
        x["F_M1"] = x["F_M1_k1024_4096"]
        x["F_M2"] = x["F_M2_k1024_4096"]
        x["F_O"] = x["F_O_k1024_4096"]
    rows.sort(key=lambda x: x["delta"])
    off = [x for x in rows if 1e-3 * 0.99 <= abs(x["delta"]) <= 0.1 * 1.01]
    fits = {}
    for arm in ("M1", "M2"):
        xx = np.log([abs(o["delta"]) for o in off])
        yy = np.log([o[f"F_{arm}"] for o in off])
        slope, se, icpt = ols(xx, yy)
        fits[arm] = {"exponent": slope, "ols_se": se, "prefactor": math.exp(icpt),
                     "max_rel_dev": {c: float(max(abs(o[f"F_{arm}"] / o["candidates"][c] - 1) for o in off))
                                     for c in off[0]["candidates"]}}
    fo = np.array([o["F_O"] for o in off])
    ad = np.array([abs(o["delta"]) for o in off])
    rank = lambda v: np.argsort(np.argsort(v))
    fits["O_spearman_rho_vs_abs_delta"] = float(np.corrcoef(rank(fo), rank(ad))[0, 1])
    res0 = [x for x in rows if abs(x["delta"]) < 1e-9]
    if res0:
        fits["at_resonance_F_M2_over_F_O"] = res0[0]["F_M2"] / res0[0]["F_O"]
    return {"rows": rows, "fits": fits}


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line)["result"] for line in open(path)]


def floors(recs):
    out = {}
    for r in recs:
        if r["sigma"] == 0.0:
            out[(r["placement"], r["K"], r["arm"], r["n_obs"], r["n_sim"], r["eps"])] = r["final_error"]
    return out


def converged(r):
    """Settled iterate: a normal stop and a last applied step <= 1e-3 of the final error (rules out stagnation
    away from the solution, which the stall test alone would label as a solver floor)."""
    hist = r["iterations"]
    last = hist[-1]
    if last.get("stopped") not in ("floor", "converged", "max_iter") or not np.isfinite(r["final_error"]):
        return False
    steps = [h["step_norm"] for h in hist if "step_norm" in h]
    if not steps:
        return False
    return steps[-1] <= 1e-3 * max(r["final_error"], 1e-300) or steps[-1] < 1e-13


def bootstrap_slope(points, n_boot=2000):
    """points: list of (seed, x, y). Resample seeds with replacement."""
    if len({p[1] for p in points}) < 2:
        return None
    seeds = sorted({p[0] for p in points})
    by = {s: [(x, y) for (ss, x, y) in points if ss == s] for s in seeds}
    x = np.array([p[1] for p in points])
    y = np.array([p[2] for p in points])
    slope, se, icpt = ols(x, y)
    boots = []
    for _ in range(n_boot):
        pick = RNG.choice(seeds, size=len(seeds), replace=True)
        xs = np.concatenate([[q[0] for q in by[s]] for s in pick])
        ys = np.concatenate([[q[1] for q in by[s]] for s in pick])
        if len(np.unique(xs)) < 2:
            continue
        boots.append(ols(xs, ys)[0])
    boots = np.array(boots)
    out = {"slope": slope, "ols_se": se, "intercept": icpt, "n_points": len(points), "n_seeds": len(seeds),
           "n_distinct_x": int(len(np.unique(x)))}
    if len(boots) >= 10:
        out["bootstrap_std"] = float(np.std(boots))
        out["bootstrap_2.5_97.5"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def e3_analysis(sub, tdir, e1):
    res = {}
    sig = load_jsonl(os.path.join(sub, "e3_sigma_scan.jsonl"))
    margin = 128   # dealiasing margin: background harmonics couple k to k +- 4n, n <~ 20
    Ks_all = load_jsonl(os.path.join(sub, "e3_K_scan.jsonl")) + load_jsonl(os.path.join(sub, "e3_K2047_refine.jsonl"))
    Ks = [r for r in Ks_all if r["K"] <= r["n_sim"] // 2 - margin]
    res_aliased = [{"K": r["K"], "n_sim": r["n_sim"], "arm": r["arm"], "seed": r["seed"],
                    "ratio_final_over_linear": r["final_error"] / r["linear_prediction_same_noise"]}
                   for r in Ks_all if r["K"] > r["n_sim"] // 2 - margin and r["sigma"] > 0]
    Ns = load_jsonl(os.path.join(sub, "e3_N_scan.jsonl"))
    eps = load_jsonl(os.path.join(sub, "e3_eps_scan.jsonl"))
    ref = load_jsonl(os.path.join(sub, "e3_refine.jsonl"))
    reso = load_jsonl(os.path.join(sub, "e3_resonance.jsonl")) + load_jsonl(os.path.join(sub, "e3_resonance_lite.jsonl"))
    fl = floors(sig + Ks + eps + reso)

    def floor_of(r):
        return fl.get((r["placement"], r["K"], r["arm"], r["n_obs"], r["n_sim"], r["eps"]))

    # P2: nonlinear vs paired linear prediction.
    p2 = {}
    for arm in ARMS:
        ratios, n_div = [], 0
        for r in sig + Ks:
            if r["arm"] != arm or r["sigma"] == 0.0 or r["placement"] != "short_d0.02":
                continue
            f0 = floor_of(r)
            if not converged(r):
                n_div += 1
                continue
            if f0 is not None and r["linear_prediction_same_noise"] < 100 * f0:
                continue
            ratios.append(r["final_error"] / r["linear_prediction_same_noise"])
        ratios = np.array(ratios)
        p2[arm] = {"n": int(len(ratios)), "n_not_converged": n_div,
                   "median_ratio": float(np.median(ratios)) if len(ratios) else None,
                   "frac_within_5pct": float(np.mean(np.abs(ratios - 1) <= 0.05)) if len(ratios) else None,
                   "min_ratio": float(ratios.min()) if len(ratios) else None,
                   "max_ratio": float(ratios.max()) if len(ratios) else None}
    res["P2_nonlinear_vs_linear"] = p2
    conv_tab = {}
    for r in sig:
        key = f"K={r['K']}/{r['arm']}/sigma={r['sigma']:.0e}"
        c = conv_tab.setdefault(key, {"n": 0, "settled": 0, "stops": {}})
        c["n"] += 1
        c["settled"] += int(converged(r))
        st = r["iterations"][-1].get("stopped")
        c["stops"][st] = c["stops"].get(st, 0) + 1
    res["sigma_scan_convergence"] = conv_tab
    res["excluded_for_dealiasing_margin"] = res_aliased

    # P3: sigma exponent per (K, arm).
    p3 = {}
    for K in sorted({r["K"] for r in sig}):
        for arm in ARMS:
            pts, excluded = [], []
            for r in sig:
                if r["K"] != K or r["arm"] != arm or r["sigma"] == 0.0:
                    continue
                f0 = floor_of(r)
                ok = converged(r) and (f0 is None or r["linear_prediction_same_noise"] >= 100 * f0)
                if ok:
                    pts.append((r["seed"], math.log(r["sigma"]), math.log(r["final_error"])))
                else:
                    excluded.append({"sigma": r["sigma"], "seed": r["seed"], "converged": converged(r),
                                     "final_error": r["final_error"]})
            sigmas_used = sorted({round(math.exp(p[1]), 14) for p in pts})
            entry = {"sigmas_used": sigmas_used, "n_excluded": len(excluded),
                     "excluded_sigmas": sorted({e["sigma"] for e in excluded})}
            if len(sigmas_used) >= 2:
                entry.update(bootstrap_slope(pts))
            entry["floor_E0"] = fl.get(("short_d0.02", K, arm, 4096, 4096, 1e-2))
            p3[f"K={K}/{arm}"] = entry
    res["P3_sigma_exponent"] = p3

    # Born bias vs eps.
    born = []
    for r in eps:
        born.append({"eps": r["eps"], "arm": r["arm"], "sigma": r["sigma"], "seed": r["seed"],
                     "born_error": r["born_error"], "final_error": r["final_error"],
                     "linear_prediction": r["linear_prediction_same_noise"]})
    bfit = {}
    for arm in ARMS:
        pts = [(b["eps"], b["born_error"]) for b in born if b["arm"] == arm and b["sigma"] == 0.0]
        if len(pts) >= 2:
            x = np.log([p[0] for p in pts]); y = np.log([p[1] for p in pts])
            slope, se, icpt = ols(x, y)
            bfit[arm] = {"born_bias_eps_exponent": slope, "ols_se": se, "prefactor": math.exp(icpt)}
    res["born_bias"] = {"rows": born, "fits": bfit}

    # K scan: compare with closed form and fit beta.
    kq = {}
    for arm in ARMS:
        A2 = np.load(os.path.join(tdir, f"transfers_short_d0.02_{arm}_A2blue.npy"))
        rows = []
        for K in sorted({r["K"] for r in Ks}):
            sel = [r for r in Ks if r["K"] == K and r["arm"] == arm and r["sigma"] > 0]
            if not sel:
                continue
            fkey = (sel[0]["placement"], K, arm, sel[0]["n_obs"], sel[0]["n_sim"], sel[0]["eps"])
            if not sel:
                continue
            e = np.array([r["final_error"] for r in sel])
            lin = np.array([r["linear_prediction_same_noise"] for r in sel])
            pred = sel[0]["sigma"] * math.sqrt(A2[K] / sel[0]["n_obs"])
            rows.append({"K": K, "rms_final_error": float(np.sqrt(np.mean(e ** 2))),
                         "rms_linear_same_noise": float(np.sqrt(np.mean(lin ** 2))),
                         "closed_form_rms": pred, "n_seeds": len(sel),
                         "all_converged": all(converged(r) for r in sel), "n_sim": sel[0]["n_sim"],
                         "floor_E0": fl.get(fkey)})
        pts = [(r["seed"], math.log(r["K"]), math.log(r["final_error"])) for r in Ks
               if r["arm"] == arm and r["sigma"] > 0 and r["K"] >= 256 and converged(r)]
        kq[arm] = {"rows": rows, "beta_fit_K_ge_256": bootstrap_slope(pts) if len(pts) > 4 else None}
    res["K_scan"] = kq

    # N scan.
    nq = {}
    for arm in ARMS:
        pts = [(r["seed"], math.log(r["n_obs"]), math.log(r["final_error"])) for r in Ns
               if r["arm"] == arm and converged(r)]
        nq[arm] = bootstrap_slope(pts) if len(pts) > 4 else None
    res["N_scan_gamma"] = nq

    # Global fit for M1, M2 at short delay.
    glob_fit = {}
    for arm in ("M1", "M2"):
        rows = []
        for r in sig + Ks + Ns:
            if r["arm"] != arm or r["sigma"] == 0.0 or r["placement"] != "short_d0.02" or not converged(r):
                continue
            if r["K"] < 256:
                continue
            f0 = floor_of(r)
            if f0 is not None and r["linear_prediction_same_noise"] < 100 * f0:
                continue
            rows.append((r["seed"], math.log(r["sigma"]), math.log(r["K"]), math.log(r["n_obs"]),
                         math.log(r["final_error"])))
        if len(rows) < 10:
            continue
        arr = np.array(rows)
        coef = multi_ols(arr[:, 1:4], arr[:, 4])
        seeds = sorted(set(arr[:, 0].astype(int)))
        boots = []
        for _ in range(2000):
            pick = RNG.choice(seeds, size=len(seeds), replace=True)
            sub_ = np.concatenate([arr[arr[:, 0] == s] for s in pick])
            boots.append(multi_ols(sub_[:, 1:4], sub_[:, 4]))
        boots = np.array(boots)
        glob_fit[arm] = {"log_C": float(coef[0]), "C": float(math.exp(coef[0])),
                         "alpha_sigma": float(coef[1]), "beta_K": float(coef[2]), "gamma_N": float(coef[3]),
                         "bootstrap_std": {"log_C": float(np.std(boots[:, 0])), "alpha": float(np.std(boots[:, 1])),
                                           "beta": float(np.std(boots[:, 2])), "gamma": float(np.std(boots[:, 3]))},
                         "n_points": len(rows), "K_min": 256}
    res["global_fit_short_delay"] = glob_fit

    # Refinement (paired).
    rq = {}
    keyf = lambda r: (r["arm"], r["seed"])
    base = {keyf(r): r for r in ref if r["n_sim"] == 4096 and r["rtol"] == 1e-12}
    for label, cond in (("N_sim_8192", lambda r: r["n_sim"] == 8192),
                        ("rtol_1e-13_atol_1e-14", lambda r: r["rtol"] == 1e-13)):
        for arm in ARMS:
            ch = []
            for r in ref:
                if cond(r) and r["arm"] == arm and keyf(r) in base:
                    b = base[keyf(r)]
                    ch.append(abs(r["final_error"] / b["final_error"] - 1))
            if ch:
                rq[f"{label}/{arm}"] = {"max_rel_change": float(max(ch)), "n": len(ch)}
    res["P8_refinement"] = rq

    # Resonance runs.
    rr = {}
    for r in reso:
        if r["sigma"] == 0.0:
            continue
        key = f"{r['placement']}/K={r['K']}/N={r['n_obs']}/{r['arm']}"
        rr.setdefault(key, []).append(r)
    rsum = {}
    for key, sel in rr.items():
        name = sel[0]["placement"]
        arm, K = sel[0]["arm"], sel[0]["K"]
        A2 = np.load(os.path.join(tdir, f"transfers_{name}_{arm}_A2blue.npy"))
        e = np.array([x["final_error"] for x in sel])
        rsum[key] = {"rms_final_error": float(np.sqrt(np.mean(e ** 2))),
                     "rms_linear_same_noise": float(np.sqrt(np.mean([x["linear_prediction_same_noise"] ** 2 for x in sel]))),
                     "closed_form_rms": sel[0]["sigma"] * math.sqrt(A2[K] / sel[0]["n_obs"]),
                     "born_rms": float(np.sqrt(np.mean([x["born_error"] ** 2 for x in sel]))),
                     "all_converged": all(converged(x) for x in sel), "n_seeds": len(sel),
                     "floor_E0": floor_of(sel[0])}
    res["resonance_runs"] = rsum
    return res


if __name__ == "__main__":
    sub, tdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    e1 = json.load(open(os.path.join(sub, "e1_gains_summary.json")))
    result = {"amplification_exponents": amplification_exponents(tdir, e1),
              "floor_table": floor_table(tdir, e1),
              "resonance_floor": resonance_floor(tdir, e1),
              "e3": e3_analysis(sub, tdir, e1)}
    json.dump(result, open(out, "w"), indent=1)
    ae = result["amplification_exponents"]["short_d0.02"]
    for arm in ARMS:
        print("beta", arm, {w: round(v["beta"], 3) for w, v in ae[arm].items() if isinstance(v, dict)},
              "C", round(ae[arm]["C_at_Kmax_over_K^1.5"], 3))
    print("floor fits", json.dumps(result["resonance_floor"]["fits"], indent=None))
    for x in result["floor_table"]:
        print("%-30s a=%.1f Rt=%.2f psi/pi=%.4f R(c)=%+.4f 2k0sinhRc=%.4f | F128+ O %.3e M1 %.4e(%d) M2 %.4e(%d) | cand %s" % (
            x["placement"], x["a"], x["initial_radial_velocity"], x["psi_over_pi"], x["terminal_radius"],
            x["two_k0_abs_sinh_Rc"], x["F_O_k128_up"], x["F_M1_k128_up"], x["argF_M1_k128_up"],
            x["F_M2_k128_up"], x["argF_M2_k128_up"], {k: round(v, 5) for k, v in x["candidates"].items()}))
    e3 = result["e3"]
    print("P2", json.dumps(e3["P2_nonlinear_vs_linear"]))
    for k, v in e3["P3_sigma_exponent"].items():
        print("P3", k, {kk: v.get(kk) for kk in ("slope", "bootstrap_std", "bootstrap_2.5_97.5", "sigmas_used", "excluded_sigmas")})
    print("global", json.dumps(e3["global_fit_short_delay"]))
    print("N", json.dumps(e3["N_scan_gamma"]))
    print("refine", json.dumps(e3["P8_refinement"]))
