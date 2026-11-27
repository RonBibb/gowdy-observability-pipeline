"""CSV views of the route-2 certificates and kernel runs (read from the JSON files).
Usage (from route2_ernst_delay): python -B make_csv.py
"""
import csv
import glob
import json
import os


def load(p):
    with open(p) as fh:
        return json.load(fh)


for name in ("flat", "gauge"):
    p = "sweep_%s_eps012.json" % name
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        continue
    r = load(p)
    cells = sorted([c for s in r["segments"].values() for c in s["cells"]], key=lambda c: c["d"][0])
    with open("sweep_%s_eps012_cells.csv" % name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["d_lo", "d_hi", "ratio_lower", "lhs_lower", "rhs_upper", "D0_upper", "D1_upper", "tangent_norm_lower"])
        for c in cells:
            w.writerow([repr(c["d"][0]), repr(c["d"][1]), c["ratio_lower"], c["lhs_lower"], c["rhs_upper"], c["D0"], c["D1"],
                        c["tangent_norm_lower"]])
with open("box_strips.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "mode", "d_lo", "d_hi", "eps_lo", "eps_hi", "strip_ok", "n_cells", "min_ratio_lower", "min_tangent_norm_lower"])
    for p in sorted(glob.glob("box_*.json")):
        if os.path.getsize(p) == 0:
            continue
        b = load(p)
        for s in b["strips"]:
            w.writerow([p, b["mode"], b["box"]["d"][0], b["box"]["d"][1], s["eps"][0], s["eps"][1], s["ok"], s["n_cells"],
                        s["min_ratio_lower"], min((c["tangent_norm_lower"] for c in s["cells"]), default="")])
with open("kernel_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "d", "N", "Mr", "steps", "class", "sigma_min_true", "sigma_min_free_flat", "sigma_min_free_transported",
                "corr_original_frame", "corr_transported_frame", "weak_x_mod_2pi", "weak_kappa_d_over_pi", "output_tail_max"])
    for p in sorted(glob.glob("kernel/svd_*.json")):
        try:
            r = load(p)
        except (json.JSONDecodeError, OSError):
            continue
        for k, v in r.items():
            if k.startswith("class_"):
                w.writerow([os.path.basename(p), r["d"], r["N"], r["Mr"], r["steps"], k[6:], v["sigma_min_true"], v["sigma_min_free"],
                            v["sigma_min_gfree"], v["corr_flat_opnorm"], v["corr_gauge_opnorm"], v["weak_dir_x_peak_mod_2pi"],
                            v["weak_dir_mean_kappa_d_over_pi"], v["output_tail_max"]])
with open("probe_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "d", "theta_star", "m", "k", "kd_over_pi", "L", "gain", "gain_over_d", "flat_free_gain"])
    for p in sorted(glob.glob("kernel/probe_*.json")):
        r = load(p)
        for x in r["rows"]:
            w.writerow([os.path.basename(p), r["d"], r["theta_star"], x["m"], x["k"], x["kd_over_pi"], x["L"], x["gain"],
                        x["gain"] / r["d"], x["flat_free_gain"]])
print("ok")
