#!/usr/bin/env python3
"""Route N4: T1's full linearization (t1_maps.py, imported unchanged from the T1 folder) at a list of delays, optionally
on M2's two-harmonic background, optionally for custom truth velocities.

Only two things differ from t1_maps.run, both in B6's pattern (b6_maps.py):
- readings are integrated backward in tau from t = 2 and restarted at every delay of the list, in increasing order;
- the background may carry M2's second harmonic: P = 1/5 + eps cos th + eta cos 2th, Q = eps sin th + eta sin 2th at
  t = 2 (P_t = -1/4, Q_t = 0). eta = 0 reproduces T1System bit for bit (checked by `selftest`).
Fields are integrated forward to tau_end exactly as in t1_maps.run (outputs at tau_end - 10 and tau_end).

usage:
  python -B n4_maps.py basis EPS ETA K N DELAYS.json OUT.npz
  python -B n4_maps.py truth EPS ETA N DELAYS.json TRUTHS.npz OUT.npz [RTOL_READ RTOL_FIELD]   (TRUTHS.npz: fP_hat, fQ_hat complex (m, Kt+1),
                                                                       velocity = Re sum_k c_k e^{ik th}, names)
  python -B n4_maps.py selftest
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

T1_DIR = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets"
sys.path.insert(0, T1_DIR)
import t1_maps as T  # noqa: E402

RTOL_R, RTOL_F, TAU_END = 1e-12, 1e-11, 40.0


class N4System(T.T1System):
    """T1System with M2's second harmonic in the background (eta = 0: T1System's own constructor is used)."""

    def __init__(self, eps, eta, K, n, cls, custom=None):
        super().__init__(eps, K, n, cls, custom)
        self.eta = float(eta)
        if eta == 0.0:
            return
        th = self.th
        P0 = T.PH + eps * np.cos(th) + eta * np.cos(2 * th)
        Q0 = eps * np.sin(th) + eta * np.sin(2 * th)
        self.B0 = np.stack([P0, np.full(n, T.VSTAR), Q0, np.zeros(n)])
        m = self.m
        # recover the input velocities from T1's own initial tangent (dV0 = -2 fP, dPi0 = -2 e^{P0_T1} fQ)
        fP = -self.T0[1] / 2
        fQ = -self.T0[3] / (2 * np.exp(T.PH + eps * np.cos(th)))
        dV0 = -2 * fP
        dPi0 = -2 * np.exp(P0) * fQ
        Pth0, Qth0 = self.S.d1(P0), self.S.d1(Q0)
        self.dlth_a = 2 * (dV0 * Pth0 + dPi0 * Qth0)
        self.defect = self.dlth_a.mean(axis=-1)
        p = self.S.prim0(self.dlth_a)
        dlam0 = p - p[:, :1]
        self.T0 = np.stack([np.zeros((m, n)), dV0, np.zeros((m, n)), dPi0, dlam0])
        self.y0 = np.concatenate([self.B0.ravel(), self.T0.ravel()])


def integrate(sysm, delays):
    order = sorted(delays.items(), key=lambda kv: kv[1])
    y, tau = sysm.y0.copy(), T.TAU0
    rd = {}
    for name, d in order:
        tau_c = -math.log(T.A0 + d)
        sol = solve_ivp(sysm.rhs, (tau, tau_c), y, method="DOP853", rtol=RTOL_R, atol=RTOL_R * 1e-2, t_eval=[tau_c])
        assert sol.success, sol.message
        y, tau = sol.y[:, -1], tau_c
        rd[name] = sysm.readings(tau, y)
    nfev_r = sysm.nfev
    y, tau = sysm.y0.copy(), T.TAU0
    fl = {}
    for te in (TAU_END - 10.0, TAU_END):
        sol = solve_ivp(sysm.rhs, (tau, te), y, method="DOP853", rtol=RTOL_F, atol=RTOL_F * 1e-2, t_eval=[te])
        assert sol.success, sol.message
        y, tau = sol.y[:, -1], te
        fl[te] = sysm.fields(tau, y)
    return rd, fl, nfev_r


def store(res, prefix, sysm, rd, fl):
    res[f"{prefix}_labels"] = np.array([f"{c}{t}{k}" for c, t, k in sysm.labels])
    res[f"{prefix}_defect"] = sysm.defect
    for name, R in rd.items():
        for ch in ("OP", "OQ", "Rc", "Ra", "Lc"):
            res[f"{prefix}_{name}_{ch}"] = R[ch]
    for j, (te, F) in enumerate(fl.items()):
        tag = "end" if j == 1 else "mid"
        for ch in ("v", "p", "q", "lam", "Pi"):
            res[f"{prefix}_{tag}_{ch}"] = F[ch]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_basis(eps, eta, K, n, delays, out):
    t0 = time.time()
    res = {}
    meta = {"mode": "basis", "eps": eps, "eta": eta, "K": K, "n": n, "rtol_read": RTOL_R, "rtol_field": RTOL_F,
            "tau_end": TAU_END, "delays": dict(sorted(delays.items(), key=lambda kv: kv[1])), "classes": {},
            "t1_maps_sha256": sha(T.__file__), "n4_maps_sha256": sha(__file__)}
    for cls in ("E", "O"):
        sysm = N4System(eps, eta, K, n, cls)
        tc = time.time()
        rd, fl, nfev_r = integrate(sysm, delays)
        store(res, cls, sysm, rd, fl)
        meta["classes"][cls] = {"m": sysm.m, "nfev_readings": nfev_r, "nfev_fields": sysm.nfev - nfev_r,
                                "wall_s": time.time() - tc,
                                "max_constraint_propagation_residual": max(v["constraint_propagation_residual"]
                                                                           for v in rd.values())}
        print(json.dumps({"eps": eps, "eta": eta, "K": K, "cls": cls, **meta["classes"][cls]}), flush=True)
    meta["wall_s"] = time.time() - t0
    np.savez(out, meta=json.dumps(meta), **res)
    print(json.dumps({"saved": out, "wall_s": meta["wall_s"], "sha256": sha(out)}), flush=True)


def run_truth(eps, eta, n, delays, truths, out):
    """Custom velocities on an n-point grid (the independent-integration truth)."""
    t0 = time.time()
    z = np.load(truths)
    cP, cQ = z["fP_hat"], z["fQ_hat"]
    names = [str(x) for x in z["names"]]
    th = 2 * math.pi * np.arange(n) / n
    ks = np.arange(cP.shape[1])
    E = np.exp(1j * np.outer(ks, th))
    fP = np.real(cP @ E)
    fQ = np.real(cQ @ E)
    labels = [("X", "cus", i) for i in range(len(names))]
    sysm = N4System(eps, eta, 0, n, "E", custom=(fP, fQ, labels))
    rd, fl, nfev_r = integrate(sysm, delays)
    res = {}
    store(res, "X", sysm, rd, fl)
    meta = {"mode": "truth", "eps": eps, "eta": eta, "n": n, "names": names, "truths_sha256": sha(truths),
            "rtol_read": RTOL_R, "rtol_field": RTOL_F, "tau_end": TAU_END,
            "delays": dict(sorted(delays.items(), key=lambda kv: kv[1])), "wall_s": time.time() - t0,
            "t1_maps_sha256": sha(T.__file__), "n4_maps_sha256": sha(__file__)}
    np.savez(out, meta=json.dumps(meta), **res)
    print(json.dumps({"saved": out, "wall_s": meta["wall_s"], "sha256": sha(out)}), flush=True)


def selftest():
    """eta = 0 must equal T1System exactly; eta != 0 must change only the background-dependent arrays."""
    a = T.T1System(1e-4, 6, 32, "O")
    b = N4System(1e-4, 0.0, 6, 32, "O")
    same = all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("B0", "T0", "y0", "dlth_a", "defect"))
    c = N4System(1e-4, 3e-6, 6, 32, "O")
    fP_rec = -c.T0[1] / 2
    ok_inputs = np.allclose(fP_rec, -a.T0[1] / 2, rtol=0, atol=1e-15)
    P0 = c.B0[0]
    dP2 = np.fft.rfft(P0)[2] / 32
    print(json.dumps({"eta0_bit_identical": bool(same), "inputs_preserved": bool(ok_inputs),
                      "P0_cos2_coefficient": [float(dP2.real), float(dP2.imag)], "expected": 1.5e-6}))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "basis":
        run_basis(float(a[2]), float(a[3]), int(a[4]), int(a[5]), json.load(open(a[6])), a[7])
    elif a[1] == "truth":
        if len(a) > 8:
            RTOL_R, RTOL_F = float(a[8]), float(a[9])
        run_truth(float(a[2]), float(a[3]), int(a[4]), json.load(open(a[5])), a[6], a[7])
    elif a[1] == "selftest":
        selftest()
