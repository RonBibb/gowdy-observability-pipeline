"""Binary128 recomputation of the low-mode observation matrix.

Integrator: Gragg-Bulirsch-Stoer (modified midpoint with smoothing, Aitken-Neville extrapolation in
h^2, step sequence 2,4,...,2L), fixed macro-step count M, everything in numpy longdouble/clongdouble
(binary128 on linux.vm aarch64).  Background Bessel values from mpmath at dps 40.
SVD: Householder QR in clongdouble, then mpmath svd_c (dps 40) of the triangular factor.

Usage: python -B ld_integrator.py <class r> <kmax> <M> <L> [quotient] [eps] > out.json
"""
import json
import math
import platform
import sys
import time

import mpmath as mp
import numpy as np

from ernst_background import Ernst, golden_delay_mp
from linearized_observation import BlochGrid, input_modes

LD, CLD = np.longdouble, np.clongdouble


def ld_from_mp(x):
    return LD(mp.nstr(x, 40))


class LDProblem:
    def __init__(self, bg, grid, ks, delay_mp):
        self.bg, self.grid = bg, grid
        self.n = grid.n
        self.a = LD(repr(bg.a))
        self.d = ld_from_mp(delay_mp)
        self.c = self.a + self.d
        self.theta = grid.theta  # longdouble grid
        self.ik = (1j * grid.k.astype(LD)).astype(CLD)
        self.k2 = grid.k.astype(LD) ** 2
        self.cache = {}
        self.ks = ks
        self.labels = [(comp, int(k)) for comp in ("P", "Q") for k in ks]
        self.B = len(self.labels)
        self.with_lambda = grid.zero_index is not None

    def fields(self, t):
        key = t.tobytes() if hasattr(t, "tobytes") else repr(t)
        if key not in self.cache:
            with mp.workdps(40):
                tm = mp.mpf(np.format_float_scientific(t, precision=40, unique=False))
            self.cache[key] = self.bg.fields_ld(tm, self.theta)
        return self.cache[key]

    def initial(self):
        Y = np.zeros((4, self.B, self.n), dtype=CLD)
        fa = self.fields(self.a)
        eminusP = np.exp(-fa["P"])
        for col, (comp, k) in enumerate(self.labels):
            m = self.grid.m[self.grid.index_of(k)]
            phase = np.exp(1j * (self.grid.k0 * m) * self.theta).astype(CLD)
            if comp == "P":
                Y[1, col] = phase
            else:
                Y[3, col] = eminusP * phase
        lam = np.zeros(self.B, dtype=CLD)
        return Y, lam

    def rhs(self, t, Y, lam):
        p, pt, q, qt = Y
        Bf = self.fields(t)
        fft, ifft = np.fft.fft, np.fft.ifft
        ph, qh = fft(p, axis=-1), fft(q, axis=-1)
        p_th, q_th = ifft(self.ik * ph, axis=-1), ifft(self.ik * qh, axis=-1)
        pss, qss = ifft(-self.k2 * ph, axis=-1), ifft(-self.k2 * qh, axis=-1)
        Qt, Qth, Pt, Pth, e2P = Bf["Qt"], Bf["Qth"], Bf["Pt"], Bf["Pth"], Bf["e2P"]
        dpt = pss - pt / t + 2 * e2P * ((Qt * Qt - Qth * Qth) * p + Qt * qt - Qth * q_th)
        dqt = qss - qt / t - 2 * (Qt * pt + Pt * qt - Qth * p_th - Pth * q_th)
        dY = np.stack([pt, dpt, qt, dqt])
        if self.with_lambda:
            dlam_t = -t * (2 * Pt * pt + 2 * Pth * p_th + 2 * p * e2P * (Qt * Qt + Qth * Qth)
                           + 2 * e2P * (Qt * qt + Qth * q_th))
            dlam = fft(dlam_t, axis=-1)[:, self.grid.zero_index] / self.n
        else:
            dlam = np.zeros(self.B, dtype=CLD)
        return dY, dlam


def gbs_step(prob, t, Y, lam, H, L):
    table = []
    for i in range(1, L + 1):
        nsub = 2 * i
        h = H / nsub
        z0Y, z0l = Y, lam
        fY, fl = prob.rhs(t, z0Y, z0l)
        z1Y, z1l = z0Y + h * fY, z0l + h * fl
        for mstep in range(1, nsub):
            fY, fl = prob.rhs(t + mstep * h, z1Y, z1l)
            z0Y, z1Y = z1Y, z0Y + 2 * h * fY
            z0l, z1l = z1l, z0l + 2 * h * fl
        fY, fl = prob.rhs(t + H, z1Y, z1l)
        yY = (z1Y + z0Y + h * fY) / 2
        yl = (z1l + z0l + h * fl) / 2
        row = [(yY, yl)]
        for j in range(1, i):
            ratio = LD(nsub) ** 2 / LD(2 * (i - j)) ** 2 - 1
            prevY, prevl = table[-1][j - 1]
            curY, curl = row[j - 1]
            row.append((curY + (curY - prevY) / ratio, curl + (curl - prevl) / ratio))
        table.append(row)
    bestY, bestl = table[-1][-1]
    prevY, _ = table[-1][-2] if L > 1 else table[-1][-1]
    err = float(np.max(np.abs(bestY - prevY)))
    return bestY, bestl, err


def integrate(prob, M, L):
    Y, lam = prob.initial()
    Y0 = Y.copy()
    H = prob.d / M
    t = prob.a
    worst = 0.0
    for step in range(M):
        Y, lam, err = gbs_step(prob, t, Y, lam, H, L)
        worst = max(worst, err)
        t = prob.a + (step + 1) * H
    return Y0, Y, lam, worst


def observation_ld(prob, Y0, YT, lam, s=0):
    a, c, n = prob.a, prob.c, prob.n
    fft, ifft = np.fft.fft, np.fft.ifft
    kw = np.sqrt(LD(1) + prob.grid.k.astype(LD) ** 2)
    Bc, Ba = prob.fields(c), prob.fields(a)
    p, pt, q, qt = YT
    q_th = ifft(prob.ik * fft(q, axis=-1), axis=-1)
    p_th = ifft(prob.ik * fft(p, axis=-1), axis=-1)
    lam_th_c = -2 * c * (pt * Bc["Pth"] + Bc["Pt"] * p_th + 2 * p * Bc["e2P"] * Bc["Qt"] * Bc["Qth"]
                         + Bc["e2P"] * (qt * Bc["Qth"] + Bc["Qt"] * q_th))
    scale = np.sqrt(c / a)
    fP, fQ = Y0[1], np.exp(Ba["P"]) * Y0[3]
    Ra = -(fP * Ba["Pth"] + fQ * np.exp(Ba["P"]) * Ba["Qth"])
    fPh, fQh = fft(fP, axis=-1) / n, fft(fQ, axis=-1) / n
    in_norm = np.sqrt(np.sum((np.abs(fPh) ** 2 + np.abs(fQh) ** 2) * kw ** (2 * s), axis=-1))
    return {
        "OP": scale * kw ** (s + 1) * (fft(p, axis=-1) / n) / in_norm[:, None],
        "OQ": scale * kw ** (s + 1) * (fft(np.exp(Bc["P"]) * q, axis=-1) / n) / in_norm[:, None],
        "Rc": scale / (2 * c) * kw ** s * (fft(lam_th_c, axis=-1) / n) / in_norm[:, None],
        "Ra": kw ** s * (fft(Ra, axis=-1) / n) / in_norm[:, None],
        "Lam": scale / (2 * c) * lam / in_norm,
    }


def householder_r(A):
    """R factor of A (m x n, m >= n) in clongdouble."""
    A = A.astype(CLD).copy()
    m, n = A.shape
    for j in range(n):
        x = A[j:, j]
        normx = np.sqrt(np.sum(np.abs(x) ** 2))
        if normx == 0:
            continue
        alpha = -np.exp(1j * np.angle(x[0])) * normx if x[0] != 0 else -normx
        v = x.copy()
        v[0] -= alpha
        vnorm2 = np.sum(np.abs(v) ** 2)
        if vnorm2 == 0:
            continue
        A[j:, j:] -= (2 / vnorm2) * np.outer(v, np.conj(v) @ A[j:, j:])
    return np.triu(A[:n, :n])


def mp_singular_values(R, dps=40):
    with mp.workdps(dps):
        M = mp.matrix(R.shape[0], R.shape[1])
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                z = R[i, j]
                M[i, j] = mp.mpc(mp.mpf(np.format_float_scientific(z.real, precision=36, unique=False)),
                                 mp.mpf(np.format_float_scientific(z.imag, precision=36, unique=False)))
        S = mp.svd_c(M, compute_uv=False)
        return sorted([S[i] for i in range(len(S))])


if __name__ == "__main__":
    r, kmax, M, L = (int(x) for x in sys.argv[1:5])
    quotient = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    eps = float(sys.argv[6]) if len(sys.argv) > 6 else 0.12
    t0 = time.time()
    bg = Ernst(eps=eps)
    with mp.workdps(40):
        dmp = golden_delay_mp(quotient)
    ks = input_modes(bg.k0, r, kmax, 0)
    need = 2 * (kmax + 64) // bg.k0 + 8
    n = min(v for v in (2 ** p2 * 3 ** p3 for p2 in range(4, 14) for p3 in range(4)) if v >= need)
    grid = BlochGrid(bg.k0, n, r, dtype=LD)
    prob = LDProblem(bg, grid, ks, dmp)
    Y0, YT, lam, err = integrate(prob, M, L)
    cols = observation_ld(prob, Y0, YT, lam)
    out = {"platform": platform.platform(), "class": r, "kmax": kmax, "M": M, "L": L, "grid": n,
           "quotient": quotient, "eps": eps, "max_extrapolation_increment": err,
           "labels": prob.labels, "k_out": [int(k) for k in grid.k]}
    # store columns as strings with 34 significant digits
    def enc(arr):
        return [[np.format_float_scientific(z.real, precision=34, unique=False),
                 np.format_float_scientific(z.imag, precision=34, unique=False)] for z in np.ravel(arr)]
    out["columns"] = {key: {"shape": list(np.shape(val)), "data": enc(val)} for key, val in cols.items()}
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out))
