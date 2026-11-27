"""Collect disc/disc_*.json into discriminator.csv (numerically observed values)."""
import csv
import glob
import json

rows = []
for f in sorted(glob.glob("disc/disc_d*_e*.json")):
    r = json.load(open(f))
    H = r["H_fourier"]
    T = r["T_bottom"]
    rows.append(dict(d=r["d"], delta=r["d"] - 1.5707963267948966, eps=r["eps"], A_p1c=r["A"], B_c=r["B"],
                     kappa_D=r["kappa_D"], H_bottom_N1024=H["1024"]["H_bottom"], Htilde_bottom_N1024=H["1024"]["Htilde_bottom"],
                     H_bottom_N512=H["512"]["H_bottom"], H_orbit_L1e5=r["H_orbit_sections"]["100000"],
                     kappa_H=r["kappa_H"], kappa_fe_fitted_u=r["kappa_fe"], T_h_bottom_N512=T["512"]["T_h"],
                     T_h_bottom_N256=T["256"]["T_h"], T_fl_bottom_N512=T["512"]["T_fl"],
                     ratio_kfe_over_kD=r["kappa_fe"] / r["kappa_D"], ratio_Th_over_kfe=T["512"]["T_h"] / r["kappa_fe"],
                     H_over_delta=H["1024"]["H_bottom"] / (r["d"] - 1.5707963267948966)))
rows.sort(key=lambda x: (x["eps"], x["d"]))
with open("discriminator.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for x in rows:
        w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in x.items()})
for x in rows:
    print(" ".join(f"{k}={v:.5g}" for k, v in x.items() if k in ("d", "eps", "kappa_D", "kappa_H", "kappa_fe_fitted_u", "T_h_bottom_N512", "ratio_kfe_over_kD", "H_over_delta")))
