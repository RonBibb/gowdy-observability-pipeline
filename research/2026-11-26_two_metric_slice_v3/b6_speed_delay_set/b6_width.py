#!/usr/bin/env python3
"""Route B6: the eps > 0 picture near the bad delays, from analysis_main.json (tests E1-E3 of NOTES 16:48:12Z).

usage: python -B b6_width.py analysis_main.json OUT.json OUT_profile.csv [analysis_robust.json]
E1: eps C_v at d_{2,1} against L* = 0.06177 (first order), and the ratio between eps = 3e-4 and 1e-4.
E2: near d_{2,1}, fit C_v^-2 = a + b (d - d0)^2 on |d - d*| <= 1e-3 (linear least squares in 1, d, d^2), so that
    L_fit = eps / sqrt(a), A_fit = 1/sqrt(b), FWHM = 2 sqrt(3 a / b), and the half-width of {C_v > 100}.
E3: eps C_v at d_{4,2}, d_{4,1}, d_{6,3}.
"""
import csv
import json
import math
import sys

import numpy as np

LSTAR = {"z2": 0.061773, "z4": 0.021164, "z4a": 0.018186, "z6": 0.004620}
A_EXACT = {"z2": 0.1584499067509684, "z4": 0.019374967618285503, "z4a": 0.017109478452452677, "z6": 0.002452661723117044}


def rows_of(res, Kp=64):
    out = {}
    for run in res["runs"]:
        for r in run["rows"]:
            if r["Kp"] == Kp:
                out.setdefault(run["eps"], {})[r["name"]] = r
    return out


def main(inp, outp, csvp, robust=None):
    res = json.load(open(inp))
    R = rows_of(res)
    R32 = rows_of(res, 32)
    eps_list = sorted(R)
    dstar = {t: R[eps_list[0]][f"{t}_p0000"]["d"] for t in LSTAR}
    out = {"E1": {}, "E2": {}, "E3": {}, "controls": {}, "Kp32_vs_64": {}}
    for e in eps_list:
        row = R[e]["z2_p0000"]
        det = row["classes"][row["class_of_max"]]["v_detail"]
        out["E1"][str(e)] = {"C_v": row["C_v"], "eps_C_v": e * row["C_v"], "over_Lstar": e * row["C_v"] / LSTAR["z2"] if e else None,
                             "reading_shares": det["reading_channel_shares"], "maximizer": det["maximizer"]["dominant"][:2]}
        out["controls"][str(e)] = {"pi2": R[e]["pi2"]["C_v"], "pi4": R[e]["pi4"]["C_v"]}
        out["Kp32_vs_64"][str(e)] = {t: R32[e][f"{t}_p0000"]["C_v"] / R[e][f"{t}_p0000"]["C_v"] - 1 for t in LSTAR}
    if 1e-4 in R and 3e-4 in R:
        out["E1"]["ratio_3e-4_over_1e-4"] = (3e-4 * R[3e-4]["z2_p0000"]["C_v"]) / (1e-4 * R[1e-4]["z2_p0000"]["C_v"])
    # E2: fits near d_{2,1}
    prof = []
    for e in eps_list:
        pts = sorted((r["d"] - dstar["z2"], r["C_v"]) for n, r in R[e].items() if n.startswith("z2_"))
        for dd, cv in pts:
            prof.append({"eps": e, "d_minus_dstar": dd, "C_v": cv})
        sel = [(dd, cv) for dd, cv in pts if abs(dd) <= 1.0001e-3]
        x = np.array([p[0] for p in sel])
        y = np.array([p[1] ** -2.0 for p in sel])
        V = np.vstack([np.ones_like(x), x, x * x]).T
        c0, c1, c2 = np.linalg.lstsq(V, y, rcond=None)[0]
        b = c2
        d0 = -c1 / (2 * b)
        a = c0 - b * d0 * d0
        model = (a + b * (x - d0) ** 2) ** -0.5
        cv = np.array([p[1] for p in sel])
        rec = {"n_points": int(len(sel)), "A_fit": float(1 / math.sqrt(b)), "A_exact": A_EXACT["z2"],
               "A_fit_over_exact": float(1 / math.sqrt(b) / A_EXACT["z2"]), "d0_minus_dstar": float(d0),
               "max_rel_dev_model": float(np.max(np.abs(model / cv - 1)))}
        if a > 0 and e > 0:
            rec.update({"L_fit": float(e / math.sqrt(a)), "L_fit_over_Lstar": float(e / math.sqrt(a) / LSTAR["z2"]),
                        "FWHM": float(2 * math.sqrt(3 * a / b)), "FWHM_over_eps": float(2 * math.sqrt(3 * a / b) / e),
                        "FWHM_pred_over_eps": 2 * math.sqrt(3) * A_EXACT["z2"] / LSTAR["z2"],
                        "peak": float(a ** -0.5)})
        else:
            rec["a"] = float(a)
        # half-width of {C_v > 100} from the sampled points (linear interpolation in C_v^-2 on each side)
        hw = {}
        for side in (1, -1):
            s_pts = sorted([(abs(dd), c) for dd, c in pts if dd * side >= 0])
            prev = None
            for ad, c in s_pts:
                if prev is not None and prev[1] > 100 >= c:
                    y0_, y1_ = prev[1] ** -2, c ** -2
                    t = (100 ** -2 - y0_) / (y1_ - y0_)
                    hw[str(side)] = prev[0] + t * (ad - prev[0])
                    break
                prev = (ad, c)
        rec["halfwidth_Cv_above_100"] = hw
        out["E2"][str(e)] = rec
    for t in ("z4", "z4a", "z6"):
        out["E3"][t] = {str(e): {"C_v": R[e][f"{t}_p0000"]["C_v"], "eps_C_v": e * R[e][f"{t}_p0000"]["C_v"],
                                 "over_Lstar": e * R[e][f"{t}_p0000"]["C_v"] / LSTAR[t] if e else None,
                                 "maximizer": R[e][f"{t}_p0000"]["classes"][R[e][f"{t}_p0000"]["class_of_max"]]["v_detail"]["maximizer"]["dominant"][:1]}
                        for e in eps_list}
    if robust:
        rr = json.load(open(robust))
        out["robustness"] = []
        base = R[1e-4]
        for run in rr["runs"]:
            for r in run["rows"]:
                if r["Kp"] == 64 and r["name"] in ("z2_p0000", "pi2", "z4_p0000"):
                    out["robustness"].append({"file": run["file"], "K": run["K"], "n": run["n"], "rtol_read": run["rtol_read"],
                                              "name": r["name"], "C_v": r["C_v"],
                                              "rel_change_vs_queue1": r["C_v"] / base[r["name"]]["C_v"] - 1})
    json.dump(out, open(outp, "w"), indent=1)
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eps", "d_minus_dstar_k2", "C_v"])
        for p in prof:
            w.writerow([p["eps"], f"{p['d_minus_dstar']:.6e}", f"{p['C_v']:.8g}"])
    print(json.dumps({k: v for k, v in out.items() if k in ("E1", "E2", "robustness")}, indent=1)[:6000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
