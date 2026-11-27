"""Route B1: float64 test of the frequency-split certificate structure for the level-s T operator (gamma form).

A_s = <D>^s T <D>^{-s} = T + E_s on L^2 (inputs y = <D>^s gamma). With P = P_{K0}, Q = I - P on inputs:
  ||A_s y|| >= ||Pi_T (T + E_s P) y|| - ||E_s Q|| ||y_Q|| = ||T (y + L y_P)|| - e_Q u >= kappa ||y + L y_P|| - e_Q u,
  L = T^+ E_s P (T^+ the left inverse), ||y + L y_P||^2 = ||(I + P L P) y_P||^2 + ||y_Q + Q L y_P||^2,
so  khat >= min_{u^2 + v^2 = 1} [ kappa sqrt(sigma_D^2 v^2 + ((u - ell v)_+)^2) - e_Q u ],
sigma_D = sigma_min(I + P L P), ell = ||Q L P||, e_Q = ||E_s Q||.  Here L is the least-squares solution on the band
|k| <= N (residual of the normal equations reported), kappa = sigma_min(T) on the band and e_Q the band value: a float
test of whether the lemma can close, NOT a certificate.

usage: python -B b1_rlemma.py OUT_JSON EPS LAM d N K0_LIST [true]
"""
import json
import math
import sys
import time

import numpy as np

import b1_tlevel as TL


def lemma_bound(kap, sD, ell, eQ, n=20001):
    th = np.linspace(0, math.pi / 2, n)
    v, u = np.cos(th), np.sin(th)
    val = kap * np.sqrt(sD ** 2 * v ** 2 + np.maximum(u - ell * v, 0) ** 2) - eQ * u
    return float(val.min())


def main(out, eps, lam, d, N, K0s, tang):
    t0 = time.time()
    if tang == "true":
        import b1_tlevel_sweep as SW
        TL.TANGENT_HOOK = SW.true_tangent_hook({})
    TL.QUOTIENT = False
    B = TL.build(eps, lam, d, N)
    kin, kmid, kout = B["kin"], B["kmid"], B["kout"]
    T = np.concatenate([B["pos1"], B["pos2"], B["vel"]], axis=0)
    Qt, Rt = np.linalg.qr(T)
    kapT = float(np.linalg.svd(Rt, compute_uv=False)[-1])
    res = dict(eps=eps, lam=lam, d=d, N=N, tangent=tang, kappa_T_band=kapT, levels=[])
    for s in (1, 2, 3):
        win = (1.0 + kin.astype(float) ** 2) ** (s / 2)
        wmid = (1.0 + kmid.astype(float) ** 2) ** (s / 2)
        wout = (1.0 + kout.astype(float) ** 2) ** (s / 2)
        A = np.concatenate([wmid[:, None] * B["pos1"], wmid[:, None] * B["pos2"], wout[:, None] * B["vel"]], axis=0) / win[None, :]
        E = A - T
        sA = float(np.linalg.svd(A, compute_uv=False)[-1])
        for K0 in K0s:
            Pm = np.abs(kin) <= K0
            Qm = ~Pm
            F = E[:, Pm]
            Lt = np.linalg.solve(Rt, Qt.conj().T @ F)          # least squares T x = F e_l on the band
            resid = T @ Lt - F
            ne_res = float(np.linalg.norm(T.conj().T @ resid, 2))
            D = np.eye(Pm.sum()) + Lt[Pm, :]
            sD = float(np.linalg.svd(D, compute_uv=False)[-1])
            ell = float(np.linalg.norm(Lt[Qm, :], 2))
            eQ = float(np.linalg.norm(E[:, Qm], 2))
            kb = lemma_bound(kapT, sD, ell, eQ)
            rec = dict(s=s, K0=K0, sigma_min_A_band=sA, sigma_D=sD, ell=ell, e_Q=eQ, normal_eq_residual=ne_res,
                       lemma_khat=kb, out_of_range_part=float(np.linalg.norm(resid, 2)))
            res["levels"].append(rec)
            print(json.dumps(rec), flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], float(a[2]), float(a[3]), {"pi/2": math.pi / 2}.get(a[4]) or float(a[4]), int(a[5]),
         [int(x) for x in a[6].split(",")], a[7] if len(a) > 7 else "leading")
