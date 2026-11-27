"""Route H2: numerical falsification test of the certified background bounds (numerically observed, not a proof).

usage: python -B h2_bg_check.py M2_DIR CELL_JSON [CELL_JSON ...] > out.json
For each certified cell JSON (h2_cert.py output: eps_max, lam, cell, bootstrap Mu_c / Mw_c, kappa_info rho_max) the
two-harmonic background is evolved at eps = eps_max (M2's m2_terminal.evolve: n = 64 spectral, DOP853 rtol 1e-13) to
c = 2 + d at the cell's endpoints and midpoint, and the true quantities are compared with the certified bounds:
  * Mu_true = max_th (|u_t| + |u_th|) / eps^2  against the bootstrap's Mu(c)  (u = P - P_h - eps p1 cos th - eta p2 cos 2th),
  * Mw_true = max_th (|w_t| + |w_th|) / eps^2  against Mw(c)  (w = Q - eps cos(t-2) sin th - eta cos(2(t-2)) sin 2th),
  * dev = max_th |U_th(c)/eps - V0|            against rho,
  * kappa_D sampled on the true background (M2's m2_kappaD.finite, 32768 points) against the certified lower bound,
  * kappa_D in the eps -> 0 geometry (m2_kappaD.leading) at the same delays.
A true value above its certified bound refutes the derivation (or the code). The bound is used for eps in (0, eps_max];
only eps = eps_max is sampled here.
"""
import json
import math
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, sys.argv[1])
import m2_terminal as T  # noqa: E402
import m2_kappaD as KD  # noqa: E402


def check(eps, lam, d):
    eta = lam * eps
    c = T.A0 + d
    P, Pt, Q, Qt = T.evolve(eps, eta, [c])[c]
    S = np.fft.fft(np.stack([P, Q]), axis=-1)
    Pth, Qth = np.real(np.fft.ifft(T.IK * S, axis=-1))
    th = T.TH
    p1, dp1 = T.pk(1, c)
    p2, dp2 = T.pk(2, c)
    PHc = T.PH - 0.5 * math.log(c / T.A0)
    dPH = -1.0 / (2 * c)
    u_t = Pt - dPH - eps * dp1 * np.cos(th) - eta * dp2 * np.cos(2 * th)
    u_th = Pth + eps * p1 * np.sin(th) + 2 * eta * p2 * np.sin(2 * th)
    w_t = Qt + eps * math.sin(d) * np.sin(th) + 2 * eta * math.sin(2 * d) * np.sin(2 * th)
    w_th = Qth - eps * math.cos(d) * np.cos(th) - 2 * eta * math.cos(2 * d) * np.cos(2 * th)
    V = np.stack([Pth / eps, np.exp(P) * Qth / eps])
    V0 = np.stack([-p1 * np.sin(th) - 2 * lam * p2 * np.sin(2 * th),
                   math.exp(PHc) * (math.cos(d) * np.cos(th) + 2 * lam * math.cos(2 * d) * np.cos(2 * th))])
    dev = float(np.max(np.linalg.norm(V - V0, axis=0)))
    kf = KD.finite(eps, lam, d)
    lead = {"p1": p1, "p2": p2, "P_h(c)": PHc}
    kl = KD.leading(lam, d, lead)
    return {"d": d, "Mu_true": float(np.max(np.abs(u_t) + np.abs(u_th)) / eps ** 2),
            "Mw_true": float(np.max(np.abs(w_t) + np.abs(w_th)) / eps ** 2), "dev_true": dev,
            "kappa_D_sampled_true_bg": kf["kappa_D"], "kappa_D_sampled_leading": kl["kappa_D"],
            "min_U_c_over_eps_sampled": kf["min_U_c_over_eps"]}


def main(files):
    out = []
    for f in files:
        for cl in json.load(open(f))["cells"]:
            eps, lam = float(Fraction(cl["eps_max"])), float(Fraction(cl["lam"]))
            d1, d2 = (float(Fraction(x)) for x in cl["cell"])
            rows = [check(eps, lam, d) for d in (d1, 0.5 * (d1 + d2), d2)]
            rec = {"file": f, "cell": cl["cell"], "eps": eps, "lam": lam,
                   "bounds": {"Mu_c": cl["bootstrap"]["Mu_c"], "Mw_c": cl["bootstrap"]["Mw_c"],
                              "rho_max": cl["kappa_info"]["rho_max"], "kappa_D_lower": cl.get("kappa_D_lower")},
                   "samples": rows}
            rec["max_ratio_true_over_bound"] = {
                "Mu": max(r["Mu_true"] for r in rows) / cl["bootstrap"]["Mu_c"],
                "Mw": max(r["Mw_true"] for r in rows) / cl["bootstrap"]["Mw_c"],
                "rho": max(r["dev_true"] for r in rows) / cl["kappa_info"]["rho_max"]}
            if cl.get("kappa_D_lower") is not None:
                rec["kappa_lower_over_min_sampled"] = cl["kappa_D_lower"] / min(
                    min(r["kappa_D_sampled_true_bg"], r["kappa_D_sampled_leading"]) for r in rows)
            out.append(rec)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[2:])
