"""Route S, S-b: the readings-side defect Delta_O on large bands, sector E, from 6B's second-order expansion.

Delta_O(K') = sup over sector-E inputs |k| <= K' of ||G_0 Pi_P (O_eps - O_0) u||_{H^2} / ||O_eps u||_3, with O_eps the
expanded readings R0 + eps R1 + eps^2 R2 (6B, assembled by T1's t1_big_speed.assemble, imported read-only; reweighted to
T1's order-three norm) and G_0 the exact eps = 0 readings-to-speed map. G_0 is formed from R0 itself: in sector E each P
column of R0 restricted to the P-channel rows (OP, Rc, Lc) has its own support, so (R0|_P)^+ acts column by column,
f_k = <a_k, y> / |a_k|^2, and G_0 y = sum_k F_0(e_k) f_k with the exact eps = 0 speed F_0(e_k) in H^2.
Also reported on the same bands: the surrogate C_v with F_0 (T1), and sup ||G_0 Pi_P O_eps u|| / ||O_eps u|| (<= ||G_0||).
Numerics: one Householder QR of the readings matrix (no Gram matrix), then svds of B R^{-1} on each leading band.

usage: python -B s_band_delta.py OUT.json EPS Kmax [VEC_OUT.npz]
"""
import json
import math
import sys
import time

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl

V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets")
import t1_big_speed as B  # noqa: E402


def main(out, eps, Kmax):
    t0 = time.time()
    Aeps, colk, colc, rowm, rowLc = B.assemble(Kmax, eps)
    Azero, _, _, _, _ = B.assemble(Kmax, 0.0)
    w3row = np.where(rowLc, 1.0, (1 + rowm ** 2) ** 1.5)
    W = sp.diags(w3row)
    M = Kmax + 2
    nrow = Aeps.shape[0]
    # P-channel rows: OP (block 0), Rc (block 2), Lc (last row)
    Prow = np.zeros(nrow, dtype=bool)
    Prow[0:(2 * M + 1)] = True
    Prow[2 * (2 * M + 1):3 * (2 * M + 1)] = True
    Prow[nrow - 1] = True
    pidx = np.nonzero(Prow)[0]
    Z3P = (W @ Azero).tocsr()[pidx].toarray()
    D3P = (W @ (Aeps - Azero)).tocsr()[pidx].toarray()
    F0v = B.f0_diag(colk, colc)["v"]                 # H^2 speed of each unit-L2 column (diagonal)
    isP = colc == "P"
    # G_0 Pi_P applied to a reading vector y: sum over P columns of F0 * <a_k, y>/|a_k|^2 on the P rows
    nrm2 = np.sum(Z3P ** 2, axis=0)
    ok = isP & (nrm2 > 1e-300)
    Gmat = np.zeros((len(colk), len(pidx)))
    Gmat[ok, :] = (F0v[ok] / nrm2[ok])[:, None] * Z3P[:, ok].T
    BO = Gmat @ D3P                                   # G_0 Pi_P (O_eps - O_0)
    BG = Gmat @ (Z3P + D3P)                           # G_0 Pi_P O_eps
    BF = np.diag(F0v)                                 # F_0
    chk = Gmat @ Z3P
    del Z3P, D3P
    A3 = (W @ Aeps).toarray()
    t_as = time.time() - t0
    res = {"eps": eps, "Kmax": Kmax, "assembly_s": t_as, "rows": [], "doc": __doc__.split("\n\n")[0]}
    # check: G_0 Pi_P O_0 = F_0 on P columns
    res["check_G0PiPO0_minus_F0_max"] = float(np.max(np.abs(chk - BF)))
    del chk
    Rfull = np.linalg.qr(A3, mode="r")
    for Kp in [x for x in (128, 256, 512, 1024, 1536, 2048) if x <= Kmax]:
        t1 = time.time()
        n = 2 * Kp + 1
        R = Rfull[:n, :n]
        Rinv = lambda x, R=R: sl.solve_triangular(R, np.ravel(x))
        RinvT = lambda y, R=R: sl.solve_triangular(R, np.ravel(y), trans="T")
        row = {"Kp": Kp}
        for name, Bm in (("Delta_O", BO), ("C_G0", BG), ("C_v_F0", BF)):
            Bn = Bm[:n, :n]
            op = spl.LinearOperator((n, n), matvec=lambda x, Bn=Bn: Bn @ Rinv(x),
                                    rmatvec=lambda y, Bn=Bn: RinvT(Bn.T @ np.ravel(y)), dtype=float)
            u, s, vt = spl.svds(op, k=1, which="LM", tol=1e-9, maxiter=5000)
            x = Rinv(vt[0])
            if name == "Delta_O" and Kp == Kmax and len(sys.argv) > 4:
                y = np.zeros(len(colk))
                y[:n] = x / np.linalg.norm(x)
                np.savez(sys.argv[4], colk=colk, colc=colc, y_dmax=y,
                         meta=json.dumps({"eps": eps, "K": Kmax, "Delta_O": float(s[0]), "what": "Delta_O maximizer"}))
            e = x ** 2 / np.sum(x ** 2)
            row[name] = float(s[0])
            row[f"{name}_maximizer"] = {"P_fraction_L2": float(e[colc[:n] == "P"].sum()),
                                        "k_centroid_L2": float((e * colk[:n]).sum()),
                                        "readings_s3_check": float(np.linalg.norm(A3[:, :n] @ x) / np.linalg.norm(vt[0]))}
        row["wall_s"] = time.time() - t1
        res["rows"].append(row)
        print(json.dumps({"eps": eps, "Kp": Kp, "Delta_O": round(row["Delta_O"], 6), "C_G0": round(row["C_G0"], 6),
                          "C_v_F0": round(row["C_v_F0"], 6),
                          "DeltaO_k_centroid": round(row["Delta_O_maximizer"]["k_centroid_L2"], 1),
                          "wall": round(row["wall_s"], 1)}), flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
