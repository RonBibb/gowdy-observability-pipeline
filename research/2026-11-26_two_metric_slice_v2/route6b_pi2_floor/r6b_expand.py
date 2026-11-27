"""Route 6B: eps-expansion R(eps) = R0 + eps R1 + eps^2 R2 of the configuration-D observation map, route 1 background.

Background (a = 2, v* = 1/2): P = P_h + eps p_1(t) cos th + eps^2 (p_20 + p_22 cos 2th) + O(eps^3),
Q = eps cos(t - a) sin th + eps^2 q_22 sin 2th + O(eps^3), P_h = 1/5 - (1/2) ln(t/2), with
p_1'' + p_1'/t + p_1 = 0 (p_1(a) = 1, p_1'(a) = 0), p_20'' + p_20'/t = -(1/2) e^{2P_h} cos 2tau,
p_22'' + p_22'/t + 4 p_22 = -(1/2) e^{2P_h}, q_22'' + 4 q_22 = -(p_1 cos tau - p_1' sin tau), zero data, tau = t - a.
For one input (channel P or Q, mode k, unit frame velocity e^{ik th}) the linearized field is expanded to second order;
order j lives on modes k + s, s in {-2..2}. The ODEs per mode are integrated with DOP853 (rtol 1e-12); the readings are
the route 3-4 rows (OP, OQ, Rc on modes |m| <= K+2; Lc; Ra on |m| <= K+2), order by order.

usage: python -B r6b_expand.py K d OUT.npz [rtol]
"""
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

A0 = 2.0
E15 = math.exp(0.2)
S = np.arange(-2, 3)
COS = np.array([0, .5, 0, .5, 0], dtype=complex)
SIN = np.array([0, .5j, 0, -.5j, 0], dtype=complex)
COS2 = np.array([.5, 0, 0, 0, .5], dtype=complex)
SIN2 = np.array([.5j, 0, 0, 0, -.5j], dtype=complex)
ONE = np.array([0, 0, 1, 0, 0], dtype=complex)
CHECK = {"dropped": 0.0}


def conv(F, B, check=False):
    """(field on offsets s) x (background on offsets r) -> offsets s + r in [-2, 2]."""
    out = np.zeros_like(F)
    for r in range(-2, 3):
        b = B[r + 2]
        if b == 0:
            continue
        if r > 0:
            out[..., r:] += F[..., :5 - r] * b
            if check:
                CHECK["dropped"] = max(CHECK["dropped"], float(np.max(np.abs(F[..., 5 - r:] * b), initial=0.0)))
        elif r < 0:
            out[..., :5 + r] += F[..., -r:] * b
            if check:
                CHECK["dropped"] = max(CHECK["dropped"], float(np.max(np.abs(F[..., :-r] * b), initial=0.0)))
        else:
            out += F * b
    return out


def bconv(A, B):
    out = np.zeros(5, dtype=complex)
    for i, s in enumerate(S):
        for j, r in enumerate(S):
            if abs(s + r) <= 2:
                out[s + r + 2] += A[i] * B[j]
            else:
                assert A[i] * B[j] == 0
    return out


def background(t, bg):
    p1, dp1, p20, dp20, p22, dp22, q22, dq22 = bg
    tau = t - A0
    c, s = math.cos(tau), math.sin(tau)
    B = {"P1": p1 * COS, "P1t": dp1 * COS, "P1th": -p1 * SIN,
         "P2": p20 * ONE + p22 * COS2, "P2t": dp20 * ONE + dp22 * COS2, "P2th": -2 * p22 * SIN2,
         "Q1t": -s * SIN, "Q1th": c * COS, "Q2t": dq22 * SIN2, "Q2th": 2 * q22 * COS2}
    B["QQm"] = bconv(B["Q1t"], B["Q1t"]) - bconv(B["Q1th"], B["Q1th"])
    B["QQp"] = bconv(B["Q1t"], B["Q1t"]) + bconv(B["Q1th"], B["Q1th"])
    B["QtQth"] = bconv(B["Q1t"], B["Q1th"])
    B["P1sq"] = bconv(B["P1"], B["P1"])
    return B


class ModeSet:
    def __init__(self, chans, ks):
        self.chans = np.asarray(chans)          # 0 = P, 1 = Q
        self.ks = np.asarray(ks, dtype=int)
        self.N = len(ks)
        self.m = self.ks[:, None] + S[None, :]
        self.ik = 1j * self.m.astype(float)
        self.m2 = (self.m.astype(float)) ** 2
        self.sel = np.zeros((self.N, 5))
        for i, k in enumerate(self.ks):
            if abs(k) <= 2:
                self.sel[i, -k + 2] = 1.0
        self.nf = self.N * 60
        self.nfev = 0

    def y0(self):
        F = np.zeros((self.N, 12, 5), dtype=complex)
        isP = self.chans == 0
        F[isP, 1, 2] = 1.0                                  # p0_t(a) = f_P
        isQ = ~isP
        F[isQ, 3, :] = E15 ** -1 * ONE                      # q_t(a) = e^{-P(a)} f_Q, expanded in eps
        F[isQ, 7, :] = -E15 ** -1 * COS
        F[isQ, 11, :] = 0.5 * E15 ** -1 * bconv(COS, COS)
        bg = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=complex)
        return np.concatenate([bg, F.ravel(), np.zeros(3 * self.N, dtype=complex)])

    def fields(self, y):
        bg = y[:8].real
        F = y[8:8 + self.nf].reshape(self.N, 12, 5)
        return bg, F

    def rhs(self, t, y, check=False):
        self.nfev += 1
        bg, F = self.fields(y)
        p1b, dp1, p20, dp20, p22, dp22, q22, dq22 = bg
        tau = t - A0
        Eh = 2.0 * math.exp(0.4) / t
        dbg = np.array([dp1, -dp1 / t - p1b,
                        dp20, -dp20 / t - 0.5 * Eh * math.cos(2 * tau),
                        dp22, -dp22 / t - 4 * p22 - 0.5 * Eh,
                        dq22, -4 * q22 - (p1b * math.cos(tau) - dp1 * math.sin(tau))], dtype=complex)
        B = background(t, bg)
        cv = lambda X, Y: conv(X, Y, check)
        p0, p0t, q0, q0t, p1, p1t, q1, q1t, p2, p2t, q2, q2t = [F[:, i] for i in range(12)]
        ik, m2 = self.ik, self.m2
        p0x, q0x, p1x, q1x = ik * p0, ik * q0, ik * p1, ik * q1
        p0tt = -p0t / t - m2 * p0
        q0tt = -m2 * q0
        s1 = cv(q0t, B["Q1t"]) - cv(q0x, B["Q1th"])
        p1tt = -p1t / t - m2 * p1 + 2 * Eh * s1
        q1tt = -m2 * q1 - 2 * (cv(p0t, B["Q1t"]) + cv(q0t, B["P1t"]) - cv(p0x, B["Q1th"]) - cv(q0x, B["P1th"]))
        p2tt = (-p2t / t - m2 * p2 + 2 * Eh * cv(p0, B["QQm"]) + 2 * Eh * (cv(q1t, B["Q1t"]) - cv(q1x, B["Q1th"]))
                + 2 * Eh * (cv(q0t, B["Q2t"]) - cv(q0x, B["Q2th"])) + 4 * Eh * cv(s1, B["P1"]))
        q2tt = -m2 * q2 - 2 * (cv(p1t, B["Q1t"]) + cv(p0t, B["Q2t"]) + cv(q1t, B["P1t"]) + cv(q0t, B["P2t"])
                               - cv(p1x, B["Q1th"]) - cv(p0x, B["Q2th"]) - cv(q1x, B["P1th"]) - cv(q0x, B["P2th"]))
        sp = cv(q0t, B["Q1t"]) + cv(q0x, B["Q1th"])
        L0 = p0t
        L1 = p1t - 2 * t * (cv(p0t, B["P1t"]) + cv(p0x, B["P1th"]) + Eh * sp)
        L2 = p2t - 2 * t * (cv(p1t, B["P1t"]) + cv(p0t, B["P2t"]) + cv(p1x, B["P1th"]) + cv(p0x, B["P2th"])
                            + Eh * cv(p0, B["QQp"]) + Eh * (cv(q1t, B["Q1t"]) + cv(q1x, B["Q1th"]))
                            + Eh * (cv(q0t, B["Q2t"]) + cv(q0x, B["Q2th"])) + 2 * Eh * cv(sp, B["P1"]))
        dF = np.stack([p0t, p0tt, q0t, q0tt, p1t, p1tt, q1t, q1tt, p2t, p2tt, q2t, q2tt], axis=1)
        dL = np.stack([np.sum(L * self.sel, axis=1) for L in (L0, L1, L2)], axis=1)
        return np.concatenate([dbg, dF.ravel(), dL.ravel()])

    def readings(self, c, y, check=False):
        bg, F = self.fields(y)
        Lc = y[8 + self.nf:].reshape(self.N, 3)
        B = background(c, bg)
        cv = lambda X, Y: conv(X, Y, check)
        Eh = 2.0 * math.exp(0.4) / c
        ePh = math.exp(0.2) * math.sqrt(A0 / c)
        p0, p0t, q0, q0t, p1, p1t, q1, q1t, p2, p2t, q2, q2t = [F[:, i] for i in range(12)]
        ik = self.ik
        wk = np.sqrt(1.0 + self.m.astype(float) ** 2)
        p0x, q0x, p1x, q1x, p2x = ik * p0, ik * q0, ik * p1, ik * q1, ik * p2
        OP = [wk * p0, wk * p1, wk * p2]
        OQ = [ePh * wk * q0, ePh * wk * (q1 + cv(q0, B["P1"])),
              ePh * wk * (q2 + cv(q1, B["P1"]) + cv(q0, B["P2"] + 0.5 * B["P1sq"]))]
        Rc0 = p0x
        Rc1 = p1x - 2 * c * (cv(p0t, B["P1th"]) + cv(p0x, B["P1t"]) + Eh * (cv(q0t, B["Q1th"]) + cv(q0x, B["Q1t"])))
        sx = cv(q0t, B["Q1th"]) + cv(q0x, B["Q1t"])
        Rc2 = p2x - 2 * c * (cv(p1t, B["P1th"]) + cv(p0t, B["P2th"]) + cv(p1x, B["P1t"]) + cv(p0x, B["P2t"])
                             + 2 * Eh * cv(p0, B["QtQth"]) + Eh * (cv(q1t, B["Q1th"]) + cv(q1x, B["Q1t"]))
                             + Eh * (cv(q0t, B["Q2th"]) + cv(q0x, B["Q2t"])) + 2 * Eh * cv(sx, B["P1"]))
        Rc = [Rc0, Rc1, Rc2]
        isP = (self.chans == 0)[:, None]
        Ra0 = np.zeros_like(p0)
        Ra1 = np.where(isP, 2 * A0 * SIN[None, :], -2 * A0 * E15 * COS[None, :])
        Ra2 = np.where(isP, 0.0, -2 * A0 * E15 * bconv(COS, COS)[None, :])
        Ra = [Ra0, Ra1, Ra2]
        return {"OP": OP, "OQ": OQ, "Rc": Rc, "Ra": Ra, "Lc": [Lc[:, j] for j in range(3)], "bg": bg}


def integrate(ms, cs, rtol=1e-12, atol=1e-15):
    out = []
    t, y = A0, ms.y0()
    for c in cs:
        sol = solve_ivp(ms.rhs, (t, c), y, method="DOP853", rtol=rtol, atol=atol, t_eval=[c])
        assert sol.success, sol.message
        y = sol.y[:, -1]
        t = c
        out.append((c, y))
    return out


def chunks_for(K):
    edges = [0, 8, 16, 32, 64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048]
    out, lo = [], 0
    for e in edges[1:] + [10 ** 9]:
        hi = min(e, K)
        if hi >= lo:
            out.append((lo, hi))
        lo = hi + 1
        if lo > K:
            break
    return out


def assemble(K, d, rtol=1e-12, verbose=True, kmin=0):
    """R[j] (j = 0, 1, 2), dense complex: rows OP, OQ, Rc (modes -M..M), Lc, Ra (-M..M); M = K + 2.
    Columns: P modes -K..K, then Q modes -K..K. Inputs are integrated in chunks of |k| (one DOP853 run per chunk)."""
    M = K + 2
    nm = 2 * M + 1
    nrow = 4 * nm + 1
    ncol = 2 * (2 * K + 1)
    R = [np.zeros((nrow, ncol), dtype=complex) for _ in range(3)]
    c = A0 + d
    bgc = None
    t0 = time.time()
    nfev = 0
    log = []
    for lo, hi in chunks_for(K):
        chans, ks = [], []
        for k in range(lo, hi + 1):
            for sgn in ((1,) if k == 0 else (1, -1)):
                for ch in (0, 1):
                    chans.append(ch)
                    ks.append(sgn * k)
        ms = ModeSet(chans, ks)
        (cc, y), = integrate(ms, [c], rtol=rtol)
        CHECK["dropped"] = 0.0
        ms.rhs(cc, y, check=True)
        rd = ms.readings(cc, y, check=True)
        bgc = rd["bg"]
        nfev += ms.nfev
        rows_i = np.arange(ms.N)
        cols = np.where(ms.chans == 0, 0, 2 * K + 1) + ms.ks + K
        for j in range(3):
            for blk, name in enumerate(("OP", "OQ", "Rc")):
                for s_i, s in enumerate(S):
                    mm = ms.ks + s
                    np.add.at(R[j], (blk * nm + mm + M, cols), rd[name][j][:, s_i])
            np.add.at(R[j], (np.full(ms.N, 3 * nm), cols), rd["Lc"][j])
            for s_i, s in enumerate(S):
                mm = ms.ks + s
                np.add.at(R[j], (3 * nm + 1 + mm + M, cols), rd["Ra"][j][:, s_i])
        rec = {"chunk": [lo, hi], "N": ms.N, "nfev": ms.nfev, "dropped_max": CHECK["dropped"],
               "t": round(time.time() - t0, 1)}
        log.append(rec)
        if verbose:
            print(json.dumps(rec), flush=True)
    return R, {"K": K, "M": M, "d": d, "c": c, "bg_c": [float(x) for x in bgc], "wall_s": time.time() - t0,
               "nfev": nfev, "rtol": rtol, "log": log}


if __name__ == "__main__":
    K = int(sys.argv[1])
    d = float(eval(sys.argv[2], {"pi": math.pi}))
    out = sys.argv[3]
    rtol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-12
    R, meta = assemble(K, d, rtol=rtol)
    np.savez(out, R0=R[0], R1=R[1], R2=R[2], K=K, M=meta["M"], d=d, c=meta["c"], rtol=rtol,
             bg_c=np.array(meta["bg_c"]), wall_s=meta["wall_s"], nfev=meta["nfev"])
    json.dump(meta, open(out.replace(".npz", "_meta.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "log"}))
