"""T1: speed and target constants at d = pi/2 on bands up to K = 2048, from route 6B's expanded readings.

The assembly of the expanded configuration-D map (R0 + eps R1 + eps^2 R2, sector E: P cos k, Q sin k, unit-L2 columns,
route 3-4 order-zero row weights) is copied from route 6B's r6b_big.py (its exp_K1024_pi2.npz plus the 1025..2048 chunk
files). New here: (i) rows reweighted to my order-three norm (OP, OQ, Rc, Ra rows times <m>^3: OP, OQ in H^4,
lambda_th in H^3; Lc unchanged); (ii) the exact eps = 0 target maps F_0 in the theorem norms (v, p, lambda_inf in H^2,
q in H^3, Pi_inf in H^1), diagonal in the column basis; (iii) on one Gram factorization (columns ordered by k, so every
band |k| <= K' is a leading block): C_F(K') = sup ||F_0 y|| / ||A3 y||, C_vel(K') (H^3 input), and the order-zero weakest
packet of each band with all its ratios computed on that same input: H^2 speed change, every order-three reading
component, and the order-zero gain (reproduction control against 6B).
Qualifications: second-order expansion (6B checked it against the full map to <= 3e-8 at eps <= 3e-4, K <= 128); sector E
only; F_0 omits the O(eps) transverse-to-speed coupling (1.6 eps k^{-1.55} per unit H^3 measured for k <= 128).

usage: python -B t1_big_speed.py OUT.json EPS Kmax
"""
import json
import math
import sys
import time

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.special import j0, y0

R2 = math.sqrt(0.5)
S = np.arange(-2, 3)
EG = 0.5772156649015329
E15 = math.exp(0.2)
SC = "/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6b"
CHUNKS = [f"{SC}/chunk_1025_1280.npz", f"{SC}/chunk_1281_1536.npz", f"{SC}/chunk_1537_1792.npz",
          f"{SC}/chunk_1793_2048.npz"]


def assemble(K, eps):
    z = np.load(f"{SC}/exp_K1024_pi2.npz")
    K0, M0 = int(z["K"]), int(z["M"])
    nm0 = 2 * M0 + 1
    ent = {j: ([], [], [], [], []) for j in range(3)}

    def add(j, co, m, ci, k, v):
        e = ent[j]
        e[0].append(co); e[1].append(m); e[2].append(ci); e[3].append(k); e[4].append(v)

    for j in range(3):
        R = z[f"R{j}"]
        rows, cols = np.nonzero(R)
        vals = R[rows, cols]
        for r, cidx, v in zip(rows, cols, vals):
            ci, k = (0, cidx - K0) if cidx < 2 * K0 + 1 else (1, cidx - (2 * K0 + 1) - K0)
            if r < 3 * nm0:
                co, m = r // nm0, r % nm0 - M0
            elif r == 3 * nm0:
                co, m = 4, 0
            else:
                co, m = 3, r - 3 * nm0 - 1 - M0
            add(j, co, m, ci, k, v)
    if K > K0:
        for f in CHUNKS:
            c = np.load(f)
            chans, ks = c["chans"], c["ks"]
            for j in range(3):
                for co, name in enumerate(("OP", "OQ", "Rc", "Ra")):
                    arr = c[f"{name}{j}"]
                    for s_i, s in enumerate(S):
                        nz = np.nonzero(arr[:, s_i])[0]
                        for i in nz:
                            add(j, co, int(ks[i] + s), int(chans[i]), int(ks[i]), arr[i, s_i])
                Lc = c["Lc"][:, j]
                for i in np.nonzero(Lc)[0]:
                    add(j, 4, 0, int(chans[i]), int(ks[i]), Lc[i])
    M = K + 2
    # columns ordered by k: P cos 0, P cos 1, Q sin 1, P cos 2, Q sin 2, ...
    def col_index(ci, k):
        return 0 if k == 0 else (2 * k - 1 if ci == 0 else 2 * k)
    ncol = 2 * K + 1
    colk = np.array([0] + [k for k in range(1, K + 1) for _ in (0, 1)])
    colc = np.array(["P"] + [c for k in range(1, K + 1) for c in ("P", "Q")])
    def row_cos(co, m):
        return co * (2 * M + 1) + m
    def row_sin(co, m):
        return co * (2 * M + 1) + (M + 1) + (m - 1)
    nrow = 4 * (2 * M + 1) + 1
    rowm = np.zeros(nrow)
    for co in range(4):
        for m in range(M + 1):
            rowm[row_cos(co, m)] = m
        for m in range(1, M + 1):
            rowm[row_sin(co, m)] = m
    rowLc = np.zeros(nrow, dtype=bool)
    rowLc[nrow - 1] = True
    A = None
    for j in range(3):
        co_, m_, ci_, k_, v_ = [np.asarray(x) for x in ent[j]]
        keep = (np.abs(k_) <= K) & (np.abs(m_) <= M)
        co_, m_, ci_, k_, v_ = co_[keep], m_[keep], ci_[keep], k_[keep], v_[keep]
        rr, cc, vv = [], [], []
        for co, m, ci, k, v in zip(co_, m_, ci_, k_, v_):
            ak = abs(k)
            if ci == 0:
                w = 1.0 if ak == 0 else R2
            else:
                if ak == 0:
                    continue
                w = (-1j * R2) if k > 0 else (1j * R2)
            col = col_index(ci, ak)
            val = w * v
            if co == 4:
                rr.append(nrow - 1); cc.append(col); vv.append(val)
                continue
            am = abs(m)
            if am == 0:
                rr.append(row_cos(co, 0)); cc.append(col); vv.append(val)
            else:
                rr.append(row_cos(co, am)); cc.append(col); vv.append(R2 * val)
                rr.append(row_sin(co, am)); cc.append(col); vv.append((1j if m > 0 else -1j) * R2 * val)
        Aj = sp.coo_matrix((np.array(vv), (np.array(rr), np.array(cc))), shape=(nrow, ncol)).tocsr()
        A = Aj * (eps ** j) if A is None else A + Aj * (eps ** j)
    A = A.real.tocsr()
    return A, colk, colc, rowm, rowLc


def f0_diag(colk, colc):
    """Exact eps = 0 target value per unit-L2 column, in the theorem norm (orthonormal output basis)."""
    k = colk.astype(float)
    kk = np.where(k == 0, 1.0, k)
    br = lambda s: (1 + k * k) ** (s / 2)
    isP = colc == "P"
    dv = np.where(k == 0, -2.0, -2 * j0(2 * k))
    dp = np.where(k == 0, 0.0, 2 * j0(2 * k) * (np.log(kk) + EG) - math.pi * y0(2 * k))
    dq = -np.sin(2 * k) / kk / E15
    dPi = -2 * E15 * np.cos(2 * k)
    return {"v": np.where(isP, dv * br(2), 0.0), "p": np.where(isP, dp * br(2), 0.0),
            "lam": np.where(isP, dp * br(2), 0.0), "q": np.where(isP, 0.0, dq * br(3)),
            "Pi": np.where(isP, 0.0, dPi * br(1))}


def main(out, eps, Kmax):
    t0 = time.time()
    A0, colk, colc, rowm, rowLc = assemble(Kmax, eps)
    t_as = time.time() - t0
    w3row = np.where(rowLc, 1.0, (1 + rowm ** 2) ** 1.5)
    A3 = sp.diags(w3row) @ A0
    win = (1 + colk.astype(float) ** 2) ** 1.5                # H^3 norm of each unit-L2 column
    A3n = (A3 @ sp.diags(1 / win)).tocsc()                   # columns of unit H^3 norm
    A0n = A0.tocsc()                                         # columns of unit L2 norm (6B's normalization)
    G3 = (A3n.T @ A3n).toarray()
    G0 = (A0n.T @ A0n).toarray()
    D = f0_diag(colk, colc)
    res = {"eps": eps, "Kmax": Kmax, "assembly_s": t_as, "rows": [], "doc": __doc__.split("\n\n")[0]}
    for Kp in [x for x in (128, 256, 512, 1024, 1536, 2048) if x <= Kmax]:
        t1 = time.time()
        n = 2 * Kp + 1
        L3 = sl.cholesky(G3[:n, :n], lower=True)
        L0 = sl.cholesky(G0[:n, :n], lower=True)
        row = {"Kp": Kp}
        # C_F = sigma_max(diag(D/win) L3^{-T}) over the band
        for F, dvec in D.items():
            d = dvec[:n] / win[:n]
            op = spl.LinearOperator((n, n),
                                    matvec=lambda x, d=d: d * sl.solve_triangular(L3, np.ravel(x), lower=True, trans="T"),
                                    rmatvec=lambda y, d=d: sl.solve_triangular(L3, d * np.ravel(y), lower=True),
                                    dtype=float)
            sv = spl.svds(op, k=1, which="LM", return_singular_vectors=True, tol=1e-8, maxiter=2000)
            s_max = float(sv[1][0])
            zvec = sv[2][0]
            yv = sl.solve_triangular(L3, zvec, lower=True, trans="T")      # H^3-normalized coordinates
            e = yv ** 2
            e /= e.sum()
            row[f"C_{F}"] = s_max
            row[f"C_{F}_maximizer_k_centroid"] = float((e * colk[:n]).sum())
            row[f"C_{F}_maximizer_P_fraction"] = float(e[colc[:n] == "P"].sum())
        # C_vel (H^3 input) = 1 / sqrt(lambda_min(G3)); order-zero weakest packet = lambda_min(G0) eigenvector
        inv3 = spl.LinearOperator((n, n), matvec=lambda x: sl.cho_solve((L3, True), np.ravel(x)), dtype=float)
        lam3 = spl.eigsh(inv3, k=1, which="LM", tol=1e-10)[0][0]
        row["C_vel_H3"] = float(math.sqrt(lam3))
        inv0 = spl.LinearOperator((n, n), matvec=lambda x: sl.cho_solve((L0, True), np.ravel(x)), dtype=float)
        lam0, vec0 = spl.eigsh(inv0, k=1, which="LM", tol=1e-12)
        y0v = vec0[:, 0]                                      # unit L2 (6B normalization), sector E
        g0 = float(np.linalg.norm(A0n[:, :n] @ y0v))
        r3 = A3[:, :n] @ y0v
        parts = {}
        nrow = A3.shape[0]
        M = Kmax + 2
        for co, name in enumerate(("OP", "OQ", "Rc", "Ra")):
            idx = np.arange(co * (2 * M + 1), (co + 1) * (2 * M + 1))
            parts[name] = float(np.linalg.norm(r3[idx]))
        parts["Lc"] = float(abs(r3[nrow - 1]))
        rd3 = float(np.linalg.norm(r3))
        packet = {"gain_s0_L2": g0, "gain_s0_over_eps2": g0 / eps ** 2, "readings_s3": rd3,
                  "readings_s3_channels": parts, "velocity_H3": float(np.linalg.norm(win[:n] * y0v)),
                  "P_fraction_L2": float((y0v[colc[:n] == "P"] ** 2).sum()),
                  "k_centroid_L2": float(((y0v ** 2) * colk[:n]).sum())}
        for F, dvec in D.items():
            fv = float(np.linalg.norm(dvec[:n] * y0v))
            packet[f"d{F}"] = fv
            packet[f"ratio_{F}"] = fv / rd3
        row["order0_weakest_packet"] = packet
        row["wall_s"] = time.time() - t1
        res["rows"].append(row)
        print(json.dumps({"eps": eps, "Kp": Kp, **{f"C_{F}": round(row[f"C_{F}"], 5) for F in D},
                          "C_vel_H3": round(row["C_vel_H3"], 1), "packet_gain_s0/eps2": round(g0 / eps ** 2, 4),
                          "packet_ratios": {F: round(packet[f"ratio_{F}"], 4) for F in D},
                          "wall": round(row["wall_s"], 1)}), flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
