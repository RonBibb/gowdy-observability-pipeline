"""Wave 2: binary128 / mpmath check of the gains at d = pi/2 (and a control delay) on route 1's background.

Direct full-grid tangent evolution in numpy longdouble (sideband_check.observe, fixed-step GBS), rows rescaled to
route 1's norms (orbit <k> dP, <k> e^P dQ; dlambda_theta unweighted; D adds dlambda_theta(a) and dLambda(c)),
admissible subspace, smallest singular values from the projected Gram matrix with mpmath (dps 40).

usage: python -B halfpi_ld.py OUT_JSON K_in n d1 [d2 ...]
"""
import json
import math
import sys
import time

import mpmath as mp
import numpy as np

import sideband_check as SB

A0, PH, VSTAR = 2.0, 0.2, 0.5


def gains_mp(rows, cfg, ks, kk, a, c):
    """rows: sideband_check observe output (Exp3 weights); rescale to route 1's norms."""
    sq = np.sqrt(np.longdouble(c) / np.longdouble(a))
    blocks = []
    for ch in cfg:
        if ch == "OP" or ch == "OQ":
            blocks.append((rows[ch] / sq).T)
        elif ch == "Rc":
            blocks.append((rows["Rc"] * (2 * np.longdouble(c)) / sq).T)
        elif ch == "Ra":
            blocks.append((rows["Ra"] * (2 * np.longdouble(a))).T)
        elif ch == "Lc":
            blocks.append((rows["Lc"] * (2 * np.longdouble(c)) / sq)[None, :])
    M = np.concatenate(blocks, axis=0)
    G = M.conj().T @ M
    mp.mp.dps = 40
    m = G.shape[0]
    Gm = mp.matrix(m, m)
    for i in range(m):
        for j in range(m):
            z = G[i, j]
            Gm[i, j] = mp.mpc(mp.mpf(str(z.real)), mp.mpf(str(z.imag)))
    cons = rows["defect"]
    cv = mp.matrix(m, 1)
    for i in range(m):
        cv[i] = mp.mpc(mp.mpf(str(cons[i].real)), mp.mpf(str(cons[i].imag)))
    # orthonormal basis of {x : sum cons_i x_i = 0}: Householder-free Gram-Schmidt on [conj(cons), I]
    vecs = [mp.matrix([mp.conj(cv[i]) for i in range(m)])]
    nrm = mp.sqrt(sum(abs(vecs[0][i]) ** 2 for i in range(m)))
    vecs[0] = vecs[0] / nrm
    basis = []
    for j in range(m):
        e = mp.matrix(m, 1)
        e[j] = 1
        for v in vecs + basis:
            proj = sum(mp.conj(v[i]) * e[i] for i in range(m))
            e = e - proj * v
        nr = mp.sqrt(sum(abs(e[i]) ** 2 for i in range(m)))
        if nr > mp.mpf("1e-20"):
            basis.append(e / nr)
        if len(basis) == m - 1:
            break
    N = mp.matrix(m, len(basis))
    for j, b in enumerate(basis):
        for i in range(m):
            N[i, j] = b[i]
    H = N.H * Gm * N
    ev = mp.eighe(H, eigvals_only=True) if hasattr(mp, "eighe") else mp.eig(H, left=False, right=False)
    ev = sorted([mp.re(x) for x in ev])
    return [float(mp.sqrt(max(x, 0))) for x in ev[:3]]


def main(out, K_in, n, ds):
    t0 = time.time()
    res = {"K_in": K_in, "n": n, "precision": "binary128 evolution, mpmath dps 40 eigenvalues", "rows": []}
    for d in ds:
        for eps in (1e-4, 3e-4):
            rows, ks, comps, kk = SB.observe(eps, 1, VSTAR, d, K_in, n, None, precision="ld", a0=A0, Ph=PH)
            c = A0 + d
            rec = {"d": d, "eps": eps}
            for name, cfg in (("O", ("OP", "OQ")), ("A", ("OP", "OQ", "Rc")), ("D", ("OP", "OQ", "Rc", "Lc", "Ra"))):
                g = gains_mp(rows, cfg, ks, kk, A0, c)
                rec[name] = {"gain": g[0], "gain2": g[1], "over_eps": g[0] / eps, "over_eps2": g[0] / eps ** 2}
            res["rows"].append(rec)
            print(json.dumps({"d": d, "eps": eps, **{k: rec[k]["gain"] for k in ("O", "A", "D")},
                              "t": time.time() - t0}), flush=True)
            json.dump(res, open(out, "w"), indent=1)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [float(x) for x in sys.argv[4:]])
