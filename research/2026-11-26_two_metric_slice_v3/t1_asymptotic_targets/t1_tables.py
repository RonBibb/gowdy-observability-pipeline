"""Route T1: CSV evidence tables from the analysis JSON files (stdlib only).

usage: python -B t1_tables.py constants.csv collapse_pi2.csv analysis_K64.json [analysis_K128.json ...]
constants.csv: one row per (eps, run K, truncation Kp, delay, configuration) with C_vel (input H^3, H^2, H^1) and the
best constants C_F in the theorem norms and the +1 / +2 variants.
collapse_pi2.csv: d = pi/2, configuration D: x = eps Kp, C_q eps, C_Pi eps, C_vel eps^2, C_vel(H^2) eps, from the largest
run available for each (eps, Kp).
"""
import csv
import json
import sys

FIELDS = ("v", "p", "q", "lam", "Pi")


def main(out1, out2, files):
    rows, best = [], {}
    for f in files:
        d = json.load(open(f))
        for r in d["runs"]:
            for t in r["table"]:
                row = {"eps": r["eps"], "K_run": r["K"], "Kp": t["Kp"], "d": t["d"], "cfg": t["cfg"],
                       "C_vel_H3": t["C_vel"], "C_vel_H2": t["C_vel_by_input_order"]["2"],
                       "C_vel_H1": t["C_vel_by_input_order"]["1"]}
                for var in ("theorem", "plus1", "plus2"):
                    for F in FIELDS:
                        row[f"C_{F}_{var}"] = t["C"][var][F]
                rows.append(row)
                if t["d"] == "pi2" and t["cfg"] == "D" and r["eps"] > 0:
                    key = (r["eps"], t["Kp"])
                    if key not in best or r["K"] > best[key]["K_run"]:
                        best[key] = row
    with open(out1, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow(row)
    with open(out2, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["eps", "Kp", "K_run", "x=eps*Kp", "C_q*eps", "C_Pi*eps", "C_vel*eps^2", "C_velH2*eps", "C_v", "C_p",
                    "C_lam"])
        for (eps, Kp), row in sorted(best.items()):
            w.writerow([eps, Kp, row["K_run"], eps * Kp, row["C_q_theorem"] * eps, row["C_Pi_theorem"] * eps,
                        row["C_vel_H3"] * eps ** 2, row["C_vel_H2"] * eps, row["C_v_theorem"], row["C_p_theorem"],
                        row["C_lam_theorem"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
