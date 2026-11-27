"""Route 4.2 analysis: per-draw nonlinear vs same-draw linear prediction, and empirical vs predicted ensemble RMS.

usage: python -B noise_analyze.py OUT_JSON OUT_CSV plan1 [plan2 ...]   (reads noise_<plan>.jsonl and noise_<plan>_summary.json)
"""
import csv
import json
import math
import sys

import numpy as np

CONFIGS = ("O", "A", "B", "C", "D")


def main(out_json, out_csv, plans):
    rows, report = [], {}
    for plan in plans:
        recs = [json.loads(l) for l in open(f"noise_{plan}.jsonl")]
        summ = json.load(open(f"noise_{plan}_summary.json"))
        groups = {}
        for r in recs:
            j = r["job"]
            key = (j["K"], j["n_obs"], j["n_sim"], j["sigma"], j["rule"], j["truth"])
            groups.setdefault(key, []).append(r)
        for key, rs in sorted(groups.items()):
            K, n_obs, n_sim, sigma, rule, truth = key
            pkey = json.dumps([[K, n_obs, n_sim], sigma, rule])
            pred = summ.get(pkey)
            for cf in CONFIGS:
                e = np.array([x["results"][cf]["err_nl"] for x in rs])
                rel = np.array([x["results"][cf]["rel_vec_diff_nl_vs_lin"] for x in rs])
                rel_bg = np.array([x["results"][cf]["rel_vec_diff_nl_vs_lin_bg"] for x in rs])
                stops = [x["results"][cf]["stop"] for x in rs]
                nr = np.array([abs(x["results"][cf]["err_nl"] / x["results"][cf]["err_lin"] - 1) for x in rs])
                nr_bg = np.array([abs(x["results"][cf]["err_nl"] / x["results"][cf]["err_lin_bg"] - 1) for x in rs])
                ok = sum(s in ("floor", "converged") for s in stops)
                M = len(rs)
                emp = float(math.sqrt(np.mean(e ** 2))) if np.all(np.isfinite(e)) else float("nan")
                row = {"plan": plan, "eps": rs[0].get("eps"), "K": K, "n_obs": n_obs, "n_sim": n_sim, "sigma": sigma,
                       "rule": rule,
                       "truth": truth, "config": cf, "M": M, "converged_or_floor": ok,
                       "per_draw_rel_vec_diff_max": float(rel.max()), "per_draw_rel_vec_diff_median": float(np.median(rel)),
                       "per_draw_rel_vec_diff_bgjac_median": float(np.median(rel_bg)),
                       "per_draw_norm_ratio_dev_max": float(nr.max()),
                       "per_draw_norm_ratio_dev_bgjac_median": float(np.median(nr_bg)),
                       "per_draw_norm_ratio_dev_bgjac_max": float(nr_bg.max()), "empirical_rms": emp}
                if pred is not None and truth == "v1":
                    p = pred["configs"][cf]
                    q = p["rms_quantiles_0.05_0.5_50_99.5_99.95pct"]
                    if pred["M_planned"] != M:
                        q = None
                    row.update({"predicted_rms": p["pred_rms"], "ratio_emp_over_pred": emp / p["pred_rms"],
                                "pred_bias": p["pred_bias"], "effective_dof": p["effective_dof"],
                                "q99_low": q[1] if q else None, "q99_high": q[3] if q else None,
                                "q999_low": q[0] if q else None, "q999_high": q[4] if q else None,
                                "inside_99": (q[1] <= emp <= q[3]) if q else None,
                                "inside_999": (q[0] <= emp <= q[4]) if q else None,
                                "v1_style_bg_pred_rms": p["pred_rms_bg_jacobian_v1_style"],
                                "whitened_sv_min": p["whitened_sv_min_background"]})
                rows.append(row)
        # inverse crime: v2 fine-grid GBS truth against v1 DOP853 truth, same draws
        fine = {(r["job"]["sigma"], r["job"]["seed"]): r for r in recs if r["job"]["truth"] == "v2fine"}
        crime = []
        for r in recs:
            j = r["job"]
            if j["truth"] != "v1" or j["rule"] != "LS" or (j["sigma"], j["seed"]) not in fine:
                continue
            if fine[(j["sigma"], j["seed"])]["job"]["K"] != j["K"]:
                continue
            f = fine[(j["sigma"], j["seed"])]
            for cf in CONFIGS:
                if "e_nl_coords" not in r["results"][cf] or "e_nl_coords" not in f["results"][cf]:
                    continue
                a = np.array(r["results"][cf]["e_nl_coords"])
                b = np.array(f["results"][cf]["e_nl_coords"])
                crime.append({"sigma": j["sigma"], "seed": j["seed"], "config": cf,
                              "abs_vec_diff": float(np.linalg.norm(a - b)),
                              "rel_to_error": float(np.linalg.norm(a - b) / np.linalg.norm(a))})
            if f.get("fine_truth_vs_v1_max_abs"):
                report.setdefault(plan, {})["fine_truth_clean_data_max_abs_diff"] = f["fine_truth_vs_v1_max_abs"]
                report[plan]["fine_info"] = f["fine_info"]
        if crime:
            report.setdefault(plan, {})["inverse_crime"] = {
                "max_rel_to_error_by_sigma_config": {f"{s}_{cf}": max(c["rel_to_error"] for c in crime
                                                                     if c["sigma"] == s and c["config"] == cf)
                                                     for s in sorted({c["sigma"] for c in crime}) for cf in CONFIGS},
                "records": crime}
    report["rows"] = rows
    json.dump(report, open(out_json, "w"), indent=1)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
