"""Route T1: linearized configuration-D readings and linearized asymptotic fields on route 1's background.

Written independently of the v2 codes, in the tail theorem's variables (tau = -log t, prop:low-velocity-difference):
  P_tau = V,  V_tau = e^{-2tau} P_thth + e^{-2P} Pi^2 - e^{2P-2tau} Q_th^2,
  Q_tau = e^{-2P} Pi,  Pi_tau = e^{-2tau} (e^{2P} Q_th)_th,  Pi = e^{2P} Q_tau,
  lambda_tau = V^2 + e^{-2tau} P_th^2 + e^{-2P} Pi^2 + e^{2P-2tau} Q_th^2,  lambda_th = 2 (V P_th + Pi Q_th).
Background at t = 2 (tau0 = -log 2): P = 1/5 + eps cos th, V = 1/2, Q = eps sin th, Pi = 0.
Unknowns: frame velocities f_P = dP_t(2), f_Q = e^{P(2)} dQ_t(2); dP(2) = dQ(2) = 0, so dV = -2 f_P, dPi = -2 e^P f_Q;
dlambda(tau0) = anchored primitive of dlambda_th(tau0) (dlambda(2, 0) = 0; mean of dlambda_th(2) = constraint defect).
Readings at t = c = 2 + d (integrated backward in tau): dP(c), e^{P(c)} dQ(c), dlambda_th(c), dLambda(c) = change of
the circle mean of dlambda from t = 2 to t = c; and dlambda_th(2).
Fields (integrated forward in tau to tau_end, r = tau - tau0): dv = dV, dp = dP - r dV, dq = dQ, dPi_inf = dPi,
dlambda_inf = dlambda - 2 r V_bg dV (linearization of lambda - r v^2).
Parity classes (background P even, Q odd): E = (f_P cos k th, k = 0..K; f_Q sin k th, k = 1..K),
O = (f_P sin k th, k = 1..K; f_Q cos k th, k = 0..K).  The classes decouple exactly.

usage: python -B t1_maps.py EPS K N OUT.npz [RTOL_READ RTOL_FIELD TAU_END]
"""
import hashlib
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

A0, PH, VSTAR = 2.0, 0.2, 0.5
TAU0 = -math.log(A0)
DELAYS = {"pi4": math.pi / 4, "pi2": math.pi / 2}


class Spec:
    def __init__(self, n):
        self.n = n
        k = np.arange(n // 2 + 1).astype(float)
        self.ik = 1j * k
        self.mk2 = -(k * k)
        if n % 2 == 0:
            self.ik[-1] = 0.0
            self.mk2[-1] = 0.0

    def d1(self, f):
        return np.fft.irfft(self.ik * np.fft.rfft(f, axis=-1), n=self.n, axis=-1)

    def d12(self, f):
        F = np.fft.rfft(f, axis=-1)
        return (np.fft.irfft(self.ik * F, n=self.n, axis=-1), np.fft.irfft(self.mk2 * F, n=self.n, axis=-1))

    def prim0(self, f):
        """Mean-zero primitive of the mean-free part of f."""
        F = np.fft.rfft(f, axis=-1)
        G = np.zeros_like(F)
        G[..., 1:] = F[..., 1:] / self.ik[1:].copy()
        if self.n % 2 == 0:
            G[..., -1] = 0.0
        return np.fft.irfft(G, n=self.n, axis=-1)


def basis(K, cls):
    labels = []
    if cls == "E":
        labels += [("P", "cos", k) for k in range(0, K + 1)]
        labels += [("Q", "sin", k) for k in range(1, K + 1)]
    else:
        labels += [("P", "sin", k) for k in range(1, K + 1)]
        labels += [("Q", "cos", k) for k in range(0, K + 1)]
    return labels


class T1System:
    def __init__(self, eps, K, n, cls, custom=None):
        """custom = (fP, fQ, labels): arbitrary real input velocities on the n-point grid, shape (m, n) each."""
        self.eps, self.K, self.n, self.cls = float(eps), int(K), int(n), cls
        self.S = Spec(n)
        th = 2 * math.pi * np.arange(n) / n
        self.th = th
        P0 = PH + eps * np.cos(th)
        Q0 = eps * np.sin(th)
        self.B0 = np.stack([P0, np.full(n, VSTAR), Q0, np.zeros(n)])
        if custom is None:
            self.labels = basis(K, cls)
            m = len(self.labels)
            fP = np.zeros((m, n))
            fQ = np.zeros((m, n))
            for i, (c, trig, k) in enumerate(self.labels):
                g = np.cos(k * th) if trig == "cos" else np.sin(k * th)
                (fP if c == "P" else fQ)[i] = g
        else:
            fP, fQ, self.labels = custom
            m = fP.shape[0]
        self.m = m
        dV0 = -2 * fP
        dPi0 = -2 * np.exp(P0) * fQ
        Pth0, Qth0 = self.S.d1(P0), self.S.d1(Q0)
        self.dlth_a = 2 * (dV0 * Pth0 + dPi0 * Qth0)
        self.defect = self.dlth_a.mean(axis=-1)
        p = self.S.prim0(self.dlth_a)
        dlam0 = p - p[:, :1]
        T0 = np.stack([np.zeros((m, n)), dV0, np.zeros((m, n)), dPi0, dlam0])
        self.T0 = T0
        self.y0 = np.concatenate([self.B0.ravel(), T0.ravel()])
        self.nfev = 0

    def rhs(self, tau, y):
        self.nfev += 1
        n, m, S = self.n, self.m, self.S
        P, V, Q, Pi = y[:4 * n].reshape(4, n)
        dP, dV, dQ, dPi, dl = y[4 * n:].reshape(5, m, n)
        e2t = math.exp(-2 * tau)
        Pth, Pthth = S.d12(P)
        Qth = S.d1(Q)
        E = np.exp(2 * P)
        Ei = np.exp(-2 * P)
        EE = np.exp(2 * P - 2 * tau)
        bP = V
        bV = e2t * Pthth + Ei * Pi * Pi - EE * Qth * Qth
        bQ = Ei * Pi
        bPi = e2t * S.d1(E * Qth)
        dPth, dPthth = S.d12(dP)
        dQth = S.d1(dQ)
        src_Pi = Ei * (2 * Pi * dPi - 2 * Pi * Pi * dP)
        src_Q = EE * (2 * Qth * Qth * dP + 2 * Qth * dQth)
        tP = dV
        tV = e2t * dPthth + src_Pi - src_Q
        tQ = Ei * (dPi - 2 * Pi * dP)
        tPi = e2t * S.d1(E * (2 * dP * Qth + dQth))
        tl = 2 * V * dV + 2 * e2t * Pth * dPth + src_Pi + src_Q
        return np.concatenate([np.stack([bP, bV, bQ, bPi]).ravel(), np.stack([tP, tV, tQ, tPi, tl]).ravel()])

    def split(self, y):
        n, m = self.n, self.m
        return y[:4 * n].reshape(4, n), y[4 * n:].reshape(5, m, n)

    def readings(self, tau, y):
        B, T = self.split(y)
        P, V, Q, Pi = B
        dP, dV, dQ, dPi, dl = T
        S = self.S
        Pth, Qth = S.d1(P), S.d1(Q)
        dPth, dQth = S.d1(dP), S.d1(dQ)
        dlth_c = 2 * (dV * Pth + V * dPth + dPi * Qth + Pi * dQth)
        dLam = dl.mean(axis=-1) - self.T0[4].mean(axis=-1)
        co = lambda x: np.fft.rfft(x, axis=-1) / self.n
        check = S.d1(dl) - dlth_c + self.defect[:, None]
        return {"OP": co(dP), "OQ": co(np.exp(P) * dQ), "Rc": co(dlth_c), "Ra": co(self.dlth_a), "Lc": dLam,
                "constraint_propagation_residual": float(np.max(np.abs(check))), "P_bg": P.copy(), "Q_bg": Q.copy()}

    def fields(self, tau, y):
        B, T = self.split(y)
        P, V, Q, Pi = B
        dP, dV, dQ, dPi, dl = T
        r = tau - TAU0
        co = lambda x: np.fft.rfft(x, axis=-1) / self.n
        return {"v": co(dV), "p": co(dP - r * dV), "q": co(dQ), "lam": co(dl - 2 * r * V * dV), "Pi": co(dPi),
                "bg_v": V.copy(), "bg_p": P - r * V, "bg_q": Q.copy(), "bg_Pi": Pi.copy()}


def run(eps, K, n, out, rtol_r=1e-12, rtol_f=1e-11, tau_end=40.0):
    t0 = time.time()
    res = {}
    meta = {"eps": eps, "K": K, "n": n, "rtol_read": rtol_r, "rtol_field": rtol_f, "tau_end": tau_end,
            "delays": DELAYS, "classes": {}}
    for cls in ("E", "O"):
        sysm = T1System(eps, K, n, cls)
        tc = time.time()
        # readings: backward in tau, restart at each output
        y, tau = sysm.y0.copy(), TAU0
        rd = {}
        for name in ("pi4", "pi2"):
            tau_c = -math.log(A0 + DELAYS[name])
            sol = solve_ivp(sysm.rhs, (tau, tau_c), y, method="DOP853", rtol=rtol_r, atol=rtol_r * 1e-2,
                            t_eval=[tau_c])  # store only the output (memory)
            assert sol.success, sol.message
            y, tau = sol.y[:, -1], tau_c
            rd[name] = sysm.readings(tau, y)
        nfev_r = sysm.nfev
        tr = time.time() - tc
        # fields: forward in tau, outputs at tau_end - 10 and tau_end
        y, tau = sysm.y0.copy(), TAU0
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
            res[f"{cls}_{name}_Pbg"] = R["P_bg"]
        for j, (te, F) in enumerate(fl.items()):
            tag = "end" if j == 1 else "mid"
            for ch in ("v", "p", "q", "lam", "Pi"):
                res[f"{cls}_{tag}_{ch}"] = F[ch]
            for ch in ("bg_v", "bg_p", "bg_q", "bg_Pi"):
                res[f"{cls}_{tag}_{ch}"] = F[ch]
        meta["classes"][cls] = {"m": sysm.m, "nfev_readings": nfev_r, "nfev_fields": sysm.nfev - nfev_r,
                                "wall_readings_s": tr, "wall_fields_s": tf,
                                "constraint_propagation_residual": {k: v["constraint_propagation_residual"]
                                                                    for k, v in rd.items()}}
        print(json.dumps({"eps": eps, "K": K, "cls": cls, **meta["classes"][cls]}), flush=True)
    meta["wall_s"] = time.time() - t0
    np.savez(out, meta=json.dumps(meta), **res)
    print(json.dumps({"saved": out, "wall_s": meta["wall_s"],
                      "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}), flush=True)


if __name__ == "__main__":
    a = sys.argv
    eps, K, n, out = float(a[1]), int(a[2]), int(a[3]), a[4]
    rr = float(a[5]) if len(a) > 5 else 1e-12
    rf = float(a[6]) if len(a) > 6 else 1e-11
    te = float(a[7]) if len(a) > 7 else 40.0
    run(eps, K, n, out, rr, rf, te)
