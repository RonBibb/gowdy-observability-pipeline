"""Route 4 on route 1's background: the reconstruction error law E = sigma A(K, eps) / sqrt(N_obs).

Reads noise_analysis_route1.json (rows from noise_analyze.py with plans r1_<eps>_sigma and r1_<eps>_KN) and the
summaries (for the exact predicted amplification ||R||_F of the truth-Jacobian prediction). For every configuration with
converged least-squares runs it fits log-log exponents of the predicted and empirical RMS against sigma, N_obs, K and eps,
and reports A = RMS sqrt(N)/sigma and eps*A.

usage: python -B error_law.py OUT_JSON
"""
import json
import math
import sys

import numpy as np

CONFIGS = ("O", "A", "B", "C", "D")


def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if len(x) < 2:
        return None
    return float(np.polyfit(x, y, 1)[0])


def main(out):
    rows = json.load(open("noise_analysis_route1.json"))["rows"]
    rows = [r for r in rows if r["rule"] == "LS" and r["truth"] == "v1"]
    res = {"note": __doc__.split("\n\n")[1].replace("\n", " "), "configs": {}}
    for cf in CONFIGS:
        rc = [r for r in rows if r["config"] == cf]
        ok = [r for r in rc if r["converged_or_floor"] == r["M"]]
        rec = {"cases": len(rc), "cases_all_converged": len(ok)}
        if not ok:
            rec["status"] = "no converged least-squares case (configuration not identifiable at these eps)"
            res["configs"][cf] = rec
            continue
        table = []
        for r in ok:
            A_pred = r["predicted_rms"] * math.sqrt(r["n_obs"]) / r["sigma"]
            A_emp = r["empirical_rms"] * math.sqrt(r["n_obs"]) / r["sigma"]
            table.append({"eps": r["eps"], "K": r["K"], "N": r["n_obs"], "sigma": r["sigma"], "M": r["M"],
                          "rms_emp": r["empirical_rms"], "rms_pred": r["predicted_rms"], "A_pred": A_pred,
                          "A_emp": A_emp, "eps_A_pred": r["eps"] * A_pred, "ratio_emp_pred": r["ratio_emp_over_pred"],
                          "inside_99": r["inside_99"]})
        rec["table"] = table
        fits = {}
        for e in sorted({t["eps"] for t in table}):
            ts = [t for t in table if t["eps"] == e and t["K"] == 32 and t["N"] == 1024]
            if len(ts) >= 2:
                fits[f"sigma_exponent_eps{e}"] = {"pred": slope([t["sigma"] for t in ts], [t["rms_pred"] for t in ts]),
                                                  "emp": slope([t["sigma"] for t in ts], [t["rms_emp"] for t in ts])}
            ts = [t for t in table if t["eps"] == e and t["K"] == 32 and t["sigma"] == 1e-11]
            if len(ts) >= 2:
                fits[f"N_exponent_eps{e}"] = {"pred": slope([t["N"] for t in ts], [t["rms_pred"] for t in ts]),
                                              "emp": slope([t["N"] for t in ts], [t["rms_emp"] for t in ts])}
            ts = [t for t in table if t["eps"] == e and t["N"] == 1024 and t["sigma"] == 1e-11]
            if len(ts) >= 2:
                fits[f"K_exponent_eps{e}"] = {"pred": slope([t["K"] for t in ts], [t["rms_pred"] for t in ts]),
                                              "emp": slope([t["K"] for t in ts], [t["rms_emp"] for t in ts]),
                                              "Ks": sorted(t["K"] for t in ts)}
        for key in {(t["K"], t["N"], t["sigma"]) for t in table}:
            ts = [t for t in table if (t["K"], t["N"], t["sigma"]) == key]
            if len({t["eps"] for t in ts}) >= 2:
                fits[f"eps_exponent_K{key[0]}_N{key[1]}_sigma{key[2]}"] = {
                    "pred": slope([t["eps"] for t in ts], [t["rms_pred"] for t in ts]),
                    "emp": slope([t["eps"] for t in ts], [t["rms_emp"] for t in ts])}
        rec["fits"] = fits
        res["configs"][cf] = rec
    json.dump(res, open(out, "w"), indent=1)
    for cf, rec in res["configs"].items():
        print(cf, rec.get("status", ""), json.dumps(rec.get("fits", {}))[:900])


if __name__ == "__main__":
    main(sys.argv[1])
