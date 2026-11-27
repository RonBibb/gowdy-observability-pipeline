"""Route B1: the frequency-split lower bound for the level-s T operator in the stacked form (DERIVATION_B1.md s. 5).

Stacked norms: ||gamma||_{H^s}^2 = sum_i C(s,i) ||d^i gamma||^2, x = B gamma = (C(s,i)^{1/2} d^i gamma)_i, and
||T gamma||_{H^s} = ||A x||, A x = (T x_i)_i + (E_i gamma)_i,  E_i = C(s,i)^{1/2} (d^i T - T d^i).
Lemma (proved): with P = {|k| <= K0}, Q its complement (on gamma), kappa a lower bound of T on L^2, e_Q >= ||E Q|| (the
certified high-band commutator bound, b1_highband.py: e_Q = max_i (kappa_cert - kQ_i)), L = (T (x) I)^+ E P,
sigma_D = min ||(I + P L P) B gamma_P|| / ||B gamma_P||, ell = max ||Q L B gamma_P|| / ||B gamma_P||:
    ||T gamma||_{H^s} >= min_{u^2+v^2=1} [ kappa sqrt(sigma_D^2 v^2 + ((u - ell v)_+)^2) - e_Q u ] ||gamma||_{H^s}.
This script evaluates sigma_D and ell in float64 on a band |k| <= N (L by least squares on the band), and the bound with
(a) kappa = 0.42200 (H2's certified lhs for the homogeneous reference with the leading tangent) and the certified e_Q,
(b) the band values of kappa and e_Q. sigma_D and ell are NOT certified here (numerically observed).

usage: python -B b1_lemma.py OUT_JSON EPS LAM d N K0_LIST TANGENT HIGHBAND_JSON
"""
import json
import math
import sys
import time

import numpy as np

import b1_tlevel as TL

KAPPA_CERT = 0.42200241996579174 * (1 - 1e-12)     # H2 lhs_lower (control JSON, h2_cell.lhs_lower)


def lemma_bound(kap, sD, ell, eQ, n=40001):
    th = np.linspace(0, math.pi / 2, n)
    v, u = np.cos(th), np.sin(th)
    return float((kap * np.sqrt(sD ** 2 * v ** 2 + np.maximum(u - ell * v, 0) ** 2) - eQ * u).min())


def main(out, eps, lam, d, N, K0s, tang, hbj):
    t0 = time.time()
    if tang == "true":
        import b1_tlevel_sweep as SW
        TL.TANGENT_HOOK = SW.true_tangent_hook({})
        TL.LCAP, TL.LACAP = 200, 60
    elif tang == "rtrue":
        import b1_remainder_bg as RB
        TL.TANGENT_HOOK = RB.hook_factory({})
        TL.LCAP, TL.LACAP = 200, 60
    TL.QUOTIENT = False
    HB = json.load(open(hbj))
    B = TL.build(eps, lam, d, N)
    kin, kmid, kout = B["kin"], B["kmid"], B["kout"]
    T = np.concatenate([B["pos1"], B["pos2"], B["vel"]], axis=0)
    kO = np.concatenate([kmid, kmid, kout]).astype(float)
    kI = kin.astype(float)
    Qt, Rt = np.linalg.qr(T)
    kapT = float(np.linalg.svd(Rt, compute_uv=False)[-1])
    res = dict(eps=eps, lam=lam, d=d, N=N, tangent=tang, kappa_T_band=kapT, kappa_cert=KAPPA_CERT, meta=B["meta"], levels=[])
    for s in (1, 2, 3):
        Es = [math.sqrt(math.comb(s, i)) * (((1j * kO) ** i)[:, None] * T - T * ((1j * kI) ** i)[None, :]) for i in range(s + 1)]
        W = (1.0 + kI ** 2) ** (s / 2)
        for K0 in K0s:
            Pm = np.abs(kin) <= K0
            Qm = ~Pm
            blocksD, blocksQ = [], []
            for i in range(s + 1):
                Li = np.linalg.solve(Rt, Qt.conj().T @ Es[i][:, Pm])
                Di = math.sqrt(math.comb(s, i)) * np.diag(((1j * kI[Pm]) ** i)) + Li[Pm, :]
                blocksD.append(Di)
                blocksQ.append(Li[Qm, :])
            Dm = np.concatenate(blocksD, axis=0) / W[Pm][None, :]
            sD = float(np.linalg.svd(Dm, compute_uv=False)[-1])
            ell = float(np.linalg.norm(np.concatenate(blocksQ, axis=0) / W[Pm][None, :], 2))
            EQ = np.concatenate([Es[i][:, Qm] for i in range(s + 1)], axis=0) / W[Qm][None, :]
            eQ_band = float(np.linalg.norm(EQ, 2))
            hb = [r for r in HB["rows"] if r["K0"] == K0]
            eQ_cert = None
            if hb:
                lv = hb[0]["levels"][s]
                eQ_cert = max(HB["kappa_lower"] - x for x in lv["kQ_i_lower"])
            rec = dict(s=s, K0=K0, sigma_D=sD, ell=ell, e_Q_band=eQ_band, e_Q_cert=eQ_cert,
                       khat_lemma_band=lemma_bound(kapT, sD, ell, eQ_band),
                       khat_lemma_cert_kappa_eQ=lemma_bound(KAPPA_CERT, sD, ell, eQ_cert) if eQ_cert is not None else None)
            res["levels"].append(rec)
            print(json.dumps(rec), flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], float(a[2]), float(a[3]), {"pi/2": math.pi / 2}.get(a[4]) or float(a[4]), int(a[5]),
         [int(x) for x in a[6].split(",")], a[7], a[8])
