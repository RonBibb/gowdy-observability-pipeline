"""Orbit-only and full-metric gains on rotating mode 1575 at delay 0.02 (a=1.6, k0=4, R(a)=0.32, R_t(a)=0).

Two independent implementations:
  (1) frame_mp: mpmath Gragg-Bulirsch-Stoer on the polar-frame mode ODE, several precisions and step refinements;
  (2) coord_spectral: float64 pseudo-spectral solve of the coordinate (P,Q) linearization, two resolutions and
      two tolerances, with frame conversion only at the two slices.
Plus the leading transport (principal) prediction.  Paper values are from full_metric_holonomy_checks.json.
"""
import json
import math
import platform
import sys
import time

import mpmath as mp
import numpy as np

import coord_spectral as cs
import frame_mp as fm

A, D, K, K0, R0 = "1.6", "0.02", 1575, 4, "0.32"
PAPER = {"orbit_gain": 4.2286728012104764e-05, "full_metric_gain": 0.11794940112447247}


def mp_row(dps, macro, depth):
    mp.mp.dps = dps
    t0 = time.time()
    res = fm.forward_transfer(A, D, K, K0, R0, macro=macro, depth=depth)
    obs = fm.observation_matrices(res, A, K, K0)
    so, sf = fm.sv2(obs["orbit"]), fm.sv2(obs["full"])
    vo = fm.min_right_vector(obs["orbit"])
    vf = fm.min_right_vector(obs["full"])
    pr = fm.principal_matrices(res, A, K, K0)
    return {
        "dps": dps, "macro_steps": macro, "gbs_depth": depth, "seconds": round(time.time() - t0, 2),
        "gbs_max_last_column_change": mp.nstr(res["gbs_last_column_change"], 5),
        "orbit_singular_values": [mp.nstr(v, 25) for v in so],
        "full_singular_values": [mp.nstr(v, 25) for v in sf],
        "orbit_weak_vector_abs_components_(e_R,e_Phi)": [mp.nstr(abs(vo[0]), 12), mp.nstr(abs(vo[1]), 12)],
        "orbit_weak_vector_relative_phase_over_pi": mp.nstr(mp.arg(vo[1] / vo[0]) / mp.pi, 12),
        "full_weak_vector_abs_components_(e_R,e_Phi)": [mp.nstr(abs(vf[0]), 12), mp.nstr(abs(vf[1]), 12)],
        "metric_row": [mp.nstr(obs["metric_row"][0, j], 15) for j in range(2)],
        "metric_row_on_orbit_weak_vector_abs": mp.nstr(abs((obs["metric_row"] * vo)[0, 0]), 15),
        "terminal_R": mp.nstr(res["R"], 20), "terminal_R_t": mp.nstr(res["Rt"], 20),
        "accumulated_connection_W": mp.nstr(res["W"], 20),
        "principal_orbit_singular_values": [mp.nstr(v, 15) for v in fm.sv2(pr["orbit"])],
        "principal_full_singular_values": [mp.nstr(v, 15) for v in fm.sv2(pr["full"])],
        "principal_metric_row": [mp.nstr(pr["metric_row"][0, j], 15) for j in range(2)],
        "exact_minus_principal_frobenius": mp.nstr(mp.norm(obs["full"] - pr["full"], 2), 10),
        "_orbit_min": so[1], "_full_min": sf[1],
    }


def coord_row(N, rtol):
    t0 = time.time()
    out = cs.observe_mode(1.6, 0.02, K, K0, 0.32, N=N, rtol=rtol)
    M = out["matrix"]
    return {"N": N, "rtol": rtol, "seconds": round(time.time() - t0, 1),
            "orbit_singular_values": cs.singular_values(M[:2]),
            "full_singular_values": cs.singular_values(M),
            "metric_row": [str(complex(v)) for v in M[2]],
            "mode_leakage_relative": out["leakage_relative"], "rhs_evaluations": out["nfev"]}


if __name__ == "__main__":
    result = {"platform": platform.platform(), "parameters": {"a": A, "d": D, "k": K, "k0": K0, "R_a": R0,
                                                             "R_t_a": 0}, "paper": PAPER}
    result["linearization_vs_sympy_max_abs"] = cs.sympy_check_linearization()
    rows = [mp_row(40, 16, 10), mp_row(40, 32, 12), mp_row(40, 64, 14), mp_row(25, 32, 12), mp_row(60, 32, 16)]
    ref = rows[2]
    for r in rows:
        r["orbit_min_rel_diff_vs_dps40_64x14"] = mp.nstr(abs(r["_orbit_min"] - ref["_orbit_min"]) / ref["_orbit_min"], 5)
        r["full_min_rel_diff_vs_dps40_64x14"] = mp.nstr(abs(r["_full_min"] - ref["_full_min"]) / ref["_full_min"], 5)
    result["mpmath_frame"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    coords = [coord_row(4096, 1e-10), coord_row(4096, 1e-12), coord_row(8192, 1e-12)]
    for c in coords:
        c["orbit_min_rel_diff_vs_mp"] = abs(c["orbit_singular_values"][1] - float(ref["_orbit_min"])) / float(ref["_orbit_min"])
        c["full_min_rel_diff_vs_mp"] = abs(c["full_singular_values"][1] - float(ref["_full_min"])) / float(ref["_full_min"])
    result["float64_coordinate_spectral"] = coords
    result["paper_rel_diff_vs_mp"] = {
        "orbit": abs(PAPER["orbit_gain"] - float(ref["_orbit_min"])) / float(ref["_orbit_min"]),
        "full": abs(PAPER["full_metric_gain"] - float(ref["_full_min"])) / float(ref["_full_min"])}
    json.dump(result, sys.stdout, indent=2)
    print()
