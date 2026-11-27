#!/usr/bin/env python3
"""Route B6: T1's full linearization F_eps (copied t1_maps.py, unchanged) evaluated at a list of delays.

The only change from t1_maps.run is the list of reading times: the readings are integrated backward in tau from t = 2
and restarted at every delay of DELAYS.json in increasing order (T1 restarts at pi/4 and pi/2 the same way); the fields
(forward in tau to tau_end) are computed exactly as in t1_maps.run. Every class, tolerance and output key is T1's, so
t1_analyze.constants() reads the output unchanged, with the delay names D00, D01, ... in place of pi4, pi2.

usage: python -B b6_maps.py EPS K N DELAYS.json OUT.npz [RTOL_READ RTOL_FIELD TAU_END]
"""
import hashlib
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

import t1_maps as T


def run(eps, K, n, delays, out, rtol_r=1e-12, rtol_f=1e-11, tau_end=40.0):
    t0 = time.time()
    order = sorted(delays.items(), key=lambda kv: kv[1])
    res = {}
    meta = {"eps": eps, "K": K, "n": n, "rtol_read": rtol_r, "rtol_field": rtol_f, "tau_end": tau_end,
            "delays": dict(order), "classes": {}, "t1_maps_sha256": hashlib.sha256(open(T.__file__, "rb").read()).hexdigest()}
    for cls in ("E", "O"):
        sysm = T.T1System(eps, K, n, cls)
        tc = time.time()
        y, tau = sysm.y0.copy(), T.TAU0
        rd = {}
        for name, d in order:
            tau_c = -math.log(T.A0 + d)
            sol = solve_ivp(sysm.rhs, (tau, tau_c), y, method="DOP853", rtol=rtol_r, atol=rtol_r * 1e-2, t_eval=[tau_c])
            assert sol.success, sol.message
            y, tau = sol.y[:, -1], tau_c
            rd[name] = sysm.readings(tau, y)
        nfev_r = sysm.nfev
        tr = time.time() - tc
        y, tau = sysm.y0.copy(), T.TAU0
        fl = {}
        for te in (tau_end - 10.0, tau_end):
            sol = solve_ivp(sysm.rhs, (tau, te), y, method="DOP853", rtol=rtol_f, atol=rtol_f * 1e-2, t_eval=[te])
            assert sol.success, sol.message
            y, tau = sol.y[:, -1], te
            fl[te] = sysm.fields(tau, y)
        tf = time.time() - tc - tr
        lab = np.array([f"{c}{t}{k}" for c, t, k in sysm.labels])
        res[f"{cls}_labels"] = lab
        res[f"{cls}_defect"] = sysm.defect
        for name, R in rd.items():
            for ch in ("OP", "OQ", "Rc", "Ra", "Lc"):
                res[f"{cls}_{name}_{ch}"] = R[ch]
        for j, (te, F) in enumerate(fl.items()):
            tag = "end" if j == 1 else "mid"
            for ch in ("v", "p", "q", "lam", "Pi"):
                res[f"{cls}_{tag}_{ch}"] = F[ch]
        meta["classes"][cls] = {"m": sysm.m, "nfev_readings": nfev_r, "nfev_fields": sysm.nfev - nfev_r,
                                "wall_readings_s": tr, "wall_fields_s": tf,
                                "max_constraint_propagation_residual": max(v["constraint_propagation_residual"]
                                                                           for v in rd.values())}
        print(json.dumps({"eps": eps, "K": K, "cls": cls, **meta["classes"][cls]}), flush=True)
    meta["wall_s"] = time.time() - t0
    np.savez(out, meta=json.dumps(meta), **res)
    print(json.dumps({"saved": out, "wall_s": meta["wall_s"],
                      "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}), flush=True)


if __name__ == "__main__":
    a = sys.argv
    eps, K, n = float(a[1]), int(a[2]), int(a[3])
    delays = json.load(open(a[4]))
    rr = float(a[6]) if len(a) > 6 else 1e-12
    rf = float(a[7]) if len(a) > 7 else 1e-11
    te = float(a[8]) if len(a) > 8 else 40.0
    run(eps, K, n, delays, a[5], rr, rf, te)
