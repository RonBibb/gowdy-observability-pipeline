"""Route B1: sweep of the T-level H^s finite-section bounds (numerically observed).

For each (eps, d, K) and tangent choice it records kg_s and kn_s of b1_tlevel.py, s = 0..3.
tangent = 'leading' uses H2's leading tangent V0; tangent = 'true' evolves the full two-harmonic background numerically
(DOP853, rtol 1e-13, spectral grid nbg) and uses U_th(c)/eps = (P_th, e^P Q_th)(c)/eps, interpolated spectrally.

usage: python -B b1_tlevel_sweep.py OUT_JSON EPS LAM TANGENT D_LIST K_LIST
   e.g. python -B b1_tlevel_sweep.py out/sweep.json 1e-4 0.03 leading 1.5698,pi/2,1.5718 64,128,256
"""
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

import b1_tlevel as TL


def evolve_background(eps, lam, c, nbg=1024, a=2.0):
    th = 2 * math.pi * np.arange(nbg) / nbg
    kb = np.fft.fftfreq(nbg, 1.0 / nbg)
    ik = 1j * kb
    ik[nbg // 2] = 0
    mk2 = -kb ** 2
    P = 0.2 + eps * np.cos(th) + lam * eps * np.cos(2 * th)
    Q = eps * np.sin(th) + lam * eps * np.sin(2 * th)
    y0 = np.concatenate([P, np.full(nbg, -0.25), Q, np.zeros(nbg)])

    def rhs(t, y):
        P, Pt, Q, Qt = y.reshape(4, nbg)
        SP, SQ = np.fft.fft(P), np.fft.fft(Q)
        Pth, Qth = np.real(np.fft.ifft(ik * SP)), np.real(np.fft.ifft(ik * SQ))
        Pxx, Qxx = np.real(np.fft.ifft(mk2 * SP)), np.real(np.fft.ifft(mk2 * SQ))
        E = np.exp(2 * P)
        return np.concatenate([Pt, -Pt / t + Pxx + E * (Qt * Qt - Qth * Qth), Qt, -Qt / t + Qxx - 2 * (Pt * Qt - Pth * Qth)])
    sol = solve_ivp(rhs, (a, c), y0, method="DOP853", rtol=1e-13, atol=1e-16, t_eval=[c])
    assert sol.success
    P, Pt, Q, Qt = sol.y[:, -1].reshape(4, nbg)
    SP, SQ = np.fft.fft(P), np.fft.fft(Q)
    return SP, SQ, nbg


def true_tangent_hook(cache):
    def hook(eps, lam, d, th):
        key = (eps, lam, d)
        if key not in cache:
            cache[key] = evolve_background(eps, lam, 2.0 + d)
        SP, SQ, nbg = cache[key]
        n = len(th)
        kb = np.fft.fftfreq(nbg, 1.0 / nbg)
        def interp(S, deriv):
            Z = np.zeros(n, dtype=complex)
            h = nbg // 2
            coef = S / nbg * ((1j * kb) if deriv else 1.0)
            coef[h] = 0
            Z[:h] = coef[:h]
            Z[-h + 1:] = coef[-h + 1:]
            return np.real(np.fft.ifft(Z) * n)
        P = interp(SP, False)
        Pth = interp(SP, True)
        Qth = interp(SQ, True)
        return Pth / eps, np.exp(P) * Qth / eps
    return hook


def parse_d(x):
    return {"pi/2": math.pi / 2}.get(x, None) or float(x)


if __name__ == "__main__":
    out, eps, lam, tang = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    ds = [parse_d(x) for x in sys.argv[5].split(",")]
    Ks = [int(x) for x in sys.argv[6].split(",")]
    cache = {}
    if tang == "true":
        TL.TANGENT_HOOK = true_tangent_hook(cache)
    recs = []
    for d in ds:
        for K in Ks:
            t0 = time.time()
            B = TL.build(eps, lam, d, K)
            r = dict(eps=eps, lam=lam, d=d, K=K, tangent=tang, meta=B["meta"], levels=TL.levels(B), wall_s=None)
            r["wall_s"] = time.time() - t0
            recs.append(r)
            print(json.dumps(dict(d=d, K=K, tangent=tang, kg=[L["kg"] for L in r["levels"]],
                                  kn=[L["kn"] for L in r["levels"]], kq=[L.get("kq") for L in r["levels"]], minV=B["meta"]["min_V0"], wall=r["wall_s"])), flush=True)
            json.dump(recs, open(out, "w"), indent=1)
