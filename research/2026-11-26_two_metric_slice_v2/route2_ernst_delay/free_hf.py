"""High-frequency limit of the free part of the kernel test (float64, numerically observed only).

For |k| >= 1/d the weight is q_k = |k| and m_k = |sin(k d)|, so for gamma = e^{ik th} g(th) the free weighted
position at a satisfies exactly
    ||sin(dD)(gamma n~)||^2 = (1/2)||g||^2 - (1/2) Re e^{i chi} int conj(g)(th) g(th+2d) C(th) dth,  chi = 2kd,
with C(th) = <n~(th), n~(th+2d)>.  The sufficient bound of the proposition replaces C by its sup s and gives
(1-s)/2.  Here lambda_hf(d) = min over chi and over envelopes g of that quadratic form, computed on a pi/2-periodic
envelope grid (Bloch class absorbed into chi), for the flat frame (n~ = n) and the transported frame
(n~ = R(phi_c) n, exact spatial transport along t = c).
Usage: python -B free_hf.py <M> <n_chi> d1 d2 ... > free_hf.json
"""
import json
import math
import sys

import numpy as np

from kernel_numerics import PER, K0, bg

A_ = 1.6


def C_fields(d, th):
    c = A_ + d
    U1 = bg(c, th)["Uth"]
    U2 = bg(c, th + 2 * d)["Uth"]
    psi1, psi2 = np.arctan2(U1[1], U1[0]), np.arctan2(U2[1], U2[0])
    xg, wg = np.polynomial.legendre.leggauss(24)
    tr = np.zeros_like(th)
    for x, wq in zip(xg, wg):
        tr += wq * d * bg(c, th + d + x * d)["om_th"]
    mu = float(np.mean(bg(c, PER * np.arange(4096) / 4096)["om_th"]))
    return np.cos(psi2 - psi1), np.cos(psi2 - psi1 + tr - 2 * d * mu)


def lam_min(Cv, d, M, n_chi):
    j = np.rint(np.fft.fftfreq(M, d=1.0 / M))
    kap = 4 * j
    F = np.fft.fft(np.eye(M), axis=0) / math.sqrt(M)          # unitary DFT
    T = F.conj().T @ np.diag(np.exp(1j * kap * 2 * d)) @ F      # (T g)(th) = g(th + 2d) on band-limited envelopes
    CT = np.diag(Cv) @ T
    best = (np.inf, None)
    chis = 2 * math.pi * np.arange(n_chi) / n_chi
    vals = []
    for chi in chis:
        B = np.exp(1j * chi) * CT
        Aop = 0.5 * np.eye(M) - 0.25 * (B + B.conj().T)
        lam = float(np.linalg.eigvalsh(Aop)[0])
        vals.append(lam)
        if lam < best[0]:
            best = (lam, chi)
    # refine chi around the best value
    lo, hi = best[1] - 2 * math.pi / n_chi, best[1] + 2 * math.pi / n_chi
    for chi in np.linspace(lo, hi, 33):
        B = np.exp(1j * chi) * CT
        Aop = 0.5 * np.eye(M) - 0.25 * (B + B.conj().T)
        lam = float(np.linalg.eigvalsh(Aop)[0])
        if lam < best[0]:
            best = (lam, chi)
    return best


if __name__ == "__main__":
    M, n_chi = int(sys.argv[1]), int(sys.argv[2])
    rows = []
    for d in map(float, sys.argv[3:]):
        th = PER * np.arange(M) / M
        Cf, Ct = C_fields(d, th)
        lf, chif = lam_min(Cf, d, M, n_chi)
        lt, chit = lam_min(Ct, d, M, n_chi)
        sf, st = float(np.max(np.abs(Cf))), float(np.max(np.abs(Ct)))
        rows.append(dict(d=d, M=M, flat_sup_bound=math.sqrt(max(0.0, (1 - sf) / 2)), flat_hf_gain=math.sqrt(max(lf, 0.0)),
                         transported_sup_bound=math.sqrt(max(0.0, (1 - st) / 2)),
                         transported_hf_gain=math.sqrt(max(lt, 0.0)), chi_flat=chif, chi_transported=chit,
                         lam_flat=lf, lam_transported=lt))
        print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    print(json.dumps(dict(rows=rows), indent=1))
