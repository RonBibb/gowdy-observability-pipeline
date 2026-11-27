"""Wave 2 analysis: gain curve CSV, refinement checks, resonance lifts, d = pi/2 scaling, high-frequency probes.

usage: python -B wave2_analyze.py   (reads wave2/*.csv and wave2/*.json; writes wave2/gain_curve.csv, wave2/summary.json)
"""
import csv
import glob
import json
import math
import os

A0 = 2.0
HALFPI_DA = math.pi / 4


def load_csv(p):
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def slope(x1, y1, x2, y2):
    return math.log(y2 / y1) / math.log(x2 / x1)


def main():
    out = {}
    scans = {}
    for p in sorted(glob.glob("wave2/scan_e*_K*_*.csv")):
        name = os.path.basename(p)[:-4]
        scans[name] = load_csv(p)
    # combined curve
    keys = ["eps", "K", "n", "method", "d", "d_over_a", "gain_A_adm", "gain_A_adm_over_eps", "gain_D_adm",
            "gain_D_adm_over_eps", "gain_O_adm", "gain_A_unc", "gain_D_unc", "A_minimizer_top", "A_minimizer_Q_mass",
            "min_abs_sin_kd_k<=K", "argmin_k_sin", "fourier_tail_top4"]
    with open("wave2/gain_curve.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for name, rows in scans.items():
            for r in rows:
                w.writerow(r)
    # minima beyond / below / window, with and without the exact d = pi/2 sample
    summ = {}
    for name, rows in scans.items():
        eps = rows[0]["eps"]
        rec = {}
        for region, lo, hi in (("below_0.778", 0.1, 0.7781173 - 1e-9), ("beyond_0.778", 0.7781173 - 1e-9, 1.5 + 1e-9),
                               ("window_0.70_0.90", 0.70 - 1e-9, 0.90 + 1e-9)):
            sub = [r for r in rows if lo <= r["d_over_a"] <= hi]
            sub_x = [r for r in sub if abs(r["d_over_a"] - HALFPI_DA) > 1e-7]
            for cf in ("A", "D"):
                if not sub:
                    continue
                m1 = min(sub, key=lambda r: r[f"gain_{cf}_adm"])
                m2 = min(sub_x, key=lambda r: r[f"gain_{cf}_adm"]) if sub_x else None
                rec[f"{region}_{cf}"] = {
                    "min_over_eps": m1[f"gain_{cf}_adm"] / eps if eps > 0 else m1[f"gain_{cf}_adm"],
                    "at_d_over_a": m1["d_over_a"],
                    "min_over_eps_excluding_d=pi/2": (m2[f"gain_{cf}_adm"] / eps if eps > 0 else m2[f"gain_{cf}_adm"])
                    if m2 else None,
                    "at_d_over_a_excl": m2["d_over_a"] if m2 else None}
        rec["max_fourier_tail"] = max(r["fourier_tail_top4"] for r in rows)
        at778 = [r for r in rows if abs(r["d_over_a"] - 0.7781173) < 1e-9]
        if at778:
            rec["at_0.7781173"] = {cf: at778[0][f"gain_{cf}_adm"] / eps for cf in ("A", "D")} if eps > 0 else None
        summ[name] = rec
    out["scan_minima"] = summ
    # truncation refinement and integrator comparison at common delays
    ref = {}
    for e in ("1e-4", "3e-4"):
        base = {round(r["d"], 9): r for r in scans.get(f"scan_e{e}_K64_dop", [])}
        for K in (16, 32):
            other = {round(r["d"], 9): r for r in scans.get(f"scan_e{e}_K{K}_dop", [])}
            common = [d for d in base if d in other]
            if not common:
                continue
            for cf in ("A", "D"):
                diffs = [abs(other[d][f"gain_{cf}_adm"] / base[d][f"gain_{cf}_adm"] - 1) for d in common]
                beyond = [abs(other[d][f"gain_{cf}_adm"] / base[d][f"gain_{cf}_adm"] - 1) for d in common
                          if d / A0 >= 0.7781173 - 1e-9]
                ref[f"eps{e}_K{K}_vs_K64_{cf}"] = {"max_rel_diff": max(diffs), "median_rel_diff": sorted(diffs)[len(diffs) // 2],
                                                   "max_rel_diff_beyond_0.778": max(beyond) if beyond else None}
        g = {round(r["d"], 9): r for r in scans.get(f"scan_e{e}_K32_gbs", [])}
        dp = {round(r["d"], 9): r for r in scans.get(f"scan_e{e}_K32_dop", [])}
        common = [d for d in g if d in dp]
        if common:
            for cf in ("A", "D"):
                diffs = [abs(g[d][f"gain_{cf}_adm"] / dp[d][f"gain_{cf}_adm"] - 1) for d in common]
                ref[f"eps{e}_K32_GBS_vs_DOP853_{cf}"] = {"max_rel_diff": max(diffs), "points": len(common)}
    out["refinement"] = ref
    # resonances
    if os.path.exists("wave2/resonances.json"):
        rz = json.load(open("wave2/resonances.json"))
        table = []
        for K in (16, 32):
            r0, r1, r3 = (rz.get(f"K{K}_eps{e}") for e in (0.0, 0.0001, 0.0003))
            if not (r0 and r1 and r3):
                continue
            for a, b, c in zip(r0["rows"], r1["rows"], r3["rows"]):
                d = a["d"]
                tags = rz["points"].get(str(round(d, 12)), [])
                row = {"K": K, "d": d, "d_over_a": d / A0, "tags": tags}
                for cf in ("A", "D"):
                    row[f"{cf}_eps0"] = a[cf]["gain"]
                    row[f"{cf}_1e-4_over_eps"] = b[cf]["gain"] / 1e-4
                    row[f"{cf}_3e-4_over_eps"] = c[cf]["gain"] / 3e-4
                    row[f"{cf}_ratio_3e-4_to_1e-4"] = c[cf]["gain"] / b[cf]["gain"]
                    row[f"{cf}_top_1e-4"] = b[cf]["top"][:2]
                table.append(row)
        out["resonances"] = table
        with open("wave2/resonance_lifts.csv", "w", newline="") as fh:
            if table:
                keys = [k for k in table[0].keys()]
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                for r in table:
                    w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    # d = pi/2 neighbourhood
    if os.path.exists("wave2/halfpi.json"):
        hp = json.load(open("wave2/halfpi.json"))
        hrec = {}
        for key, v in hp.items():
            if not isinstance(v, dict) or "rows" not in v:
                continue
            hrec[key] = [{"delta": r["d"] - math.pi / 2, "A": r["A"]["gain"], "D": r["D"]["gain"], "O": r["O"]["gain"],
                          "A_top": r["A"]["top"][:2]} for r in v["rows"]]
        out["halfpi"] = hrec
        sc = {}
        for K in (16, 32, 64):
            vals = {}
            for e in (3e-5, 1e-4, 3e-4, 1e-3):
                v = hp.get(f"K{K}_eps{e}")
                if v:
                    r = [x for x in v["rows"] if abs(x["d"] - math.pi / 2) < 1e-14][0]
                    vals[e] = (r["A"]["gain"], r["D"]["gain"])
            es = sorted(vals)
            if len(es) >= 2:
                sc[f"K{K}"] = {"A_exponents": [slope(es[i], vals[es[i]][0], es[i + 1], vals[es[i + 1]][0]) for i in range(len(es) - 1)],
                               "D_exponents": [slope(es[i], vals[es[i]][1], es[i + 1], vals[es[i + 1]][1]) for i in range(len(es) - 1)],
                               "A_over_eps2": {str(e): vals[e][0] / e ** 2 for e in es},
                               "D_over_eps": {str(e): vals[e][1] / e for e in es}}
        out["halfpi_scaling"] = sc
    if os.path.exists("wave2/halfpi_ld.json"):
        out["halfpi_binary128"] = json.load(open("wave2/halfpi_ld.json"))["rows"]
    # probes
    if os.path.exists("wave2/probes.json"):
        pr = json.load(open("wave2/probes.json"))
        prec = {}
        for key, v in pr.items():
            if not isinstance(v, dict) or "rows" not in v:
                continue
            eps = 1e-4 if "eps0.0001" in key else 3e-4
            rows = v["rows"]
            win = [r for r in rows if 1.4 <= r["d"] <= 1.8 and abs(r["d"] - math.pi / 2) > 1e-9]
            hp_ = [r for r in rows if abs(r["d"] - math.pi / 2) < 1e-9]
            allx = [r for r in rows if abs(r["d"] - math.pi / 2) > 1e-9]
            beyond = [r for r in allx if r["d"] / A0 >= 0.7781173]
            prec[key] = {
                "points": len(rows),
                "window_min_A_over_eps_excl_pi2": min(r["A"]["gain"] for r in win) / eps if win else None,
                "window_min_D_over_eps_excl_pi2": min(r["D"]["gain"] for r in win) / eps if win else None,
                "beyond_min_A_over_eps_excl_pi2": min(r["A"]["gain"] for r in beyond) / eps if beyond else None,
                "beyond_min_D_over_eps_excl_pi2": min(r["D"]["gain"] for r in beyond) / eps if beyond else None,
                "all_min_A_over_eps_excl_pi2": min(r["A"]["gain"] for r in allx) / eps if allx else None,
                "at_pi2_A_over_eps": hp_[0]["A"]["gain"] / eps if hp_ else None,
                "at_pi2_A_over_eps2": hp_[0]["A"]["gain"] / eps ** 2 if hp_ else None,
                "at_pi2_D_over_eps": hp_[0]["D"]["gain"] / eps if hp_ else None}
        out["probes"] = prec
        with open("wave2/probe_gains.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run", "d", "d_over_a", "gain_A", "gain_D", "A_top"])
            for key, v in pr.items():
                if isinstance(v, dict) and "rows" in v:
                    for r in v["rows"]:
                        w.writerow([key, r["d"], r["d"] / A0, r["A"]["gain"], r["D"]["gain"], json.dumps(r["A"]["top"][:2])])
    json.dump(out, open("wave2/summary.json", "w"), indent=1)
    print(json.dumps({"scan_minima": summ, "refinement": ref}, indent=0)[:6000])


if __name__ == "__main__":
    main()
