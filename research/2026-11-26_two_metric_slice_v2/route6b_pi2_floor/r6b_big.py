"""Route 6B: sector-E gains of the expanded configuration-D map at large K, from a dense K0 assembly plus chunk files.

Sector E (inputs P cos k th, Q sin k th) carries no momentum constraint; at K <= 1024 and eps <= 3e-4 its bottom is below
sector O's, which exceeds it by <= 5e-6 relative for K >= 512 (an_K512_pi2.json, an_K1024_pi2.json). Sparse real-basis assembly, dense SVD per (eps, K).

usage: python -B r6b_big.py EXP_K0.npz OUT.json Ks eps_list chunk1.npz [chunk2.npz ...]
  Ks, eps_list: comma-separated
"""
import json
import math
import sys
import time

import numpy as np
import scipy.sparse as sp

R2 = math.sqrt(0.5)
S = np.arange(-2, 3)


def main():
    exp, out = sys.argv[1], sys.argv[2]
    Ks = [int(x) for x in sys.argv[3].split(",")]
    epss = [float(x) for x in sys.argv[4].split(",")]
    chunks = sys.argv[5:]
    z = np.load(exp)
    K0, M0 = int(z["K"]), int(z["M"])
    nm0 = 2 * M0 + 1
    Kmax = max(Ks)
    # complex entries as dict-of-lists: (order) -> rows (channel, m), cols (channel, k), values
    ent = {j: ([], [], [], [], []) for j in range(3)}      # ch_out, m, ch_in, k, val ; ch_out in OP,OQ,Rc,Ra,Lc = 0..4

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
    for f in chunks:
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
    res = {"K0_file": exp, "chunks": chunks, "cases": []}
    for K in sorted(Ks):
        M = K + 2
        # sector E real basis: inputs P cos k (k>=0), Q sin k (k>=1); output real coefficients per channel
        def col_index(ci, k):
            return k if ci == 0 else (K + 1) + (k - 1)
        ncol = (K + 1) + K
        # output real rows: for channels OP, OQ, Rc, Ra: cos m (m>=0) and sin m (m>=1); Lc one row
        def row_cos(co, m):
            return co * (2 * M + 1) + m
        def row_sin(co, m):
            return co * (2 * M + 1) + (M + 1) + (m - 1)
        nrow = 4 * (2 * M + 1) + 1
        mats = []
        for j in range(3):
            co_, m_, ci_, k_, v_ = [np.asarray(x) for x in ent[j]]
            keep = (np.abs(k_) <= K) & (np.abs(m_) <= M)
            co_, m_, ci_, k_, v_ = co_[keep], m_[keep], ci_[keep], k_[keep], v_[keep]
            # input combination for sector E: P cos k = (e_k + e_-k)/sqrt2 (k>0), e_0 (k=0); Q sin k = (-i e_k + i e_-k)/sqrt2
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
                    # real coefficients: cos: (out_m + out_-m)/sqrt2 ; sin: (i out_m - i out_-m)/sqrt2
                    rr.append(row_cos(co, am)); cc.append(col); vv.append(R2 * val)
                    rr.append(row_sin(co, am)); cc.append(col); vv.append((1j if m > 0 else -1j) * R2 * val)
            A = sp.coo_matrix((np.array(vv), (np.array(rr), np.array(cc))), shape=(nrow, ncol)).tocsr()
            mats.append(A)
        imag = max(float(abs(Aj.imag).max()) if Aj.nnz else 0.0 for Aj in mats)
        for eps in epss:
            t0 = time.time()
            A = (mats[0] + eps * mats[1] + eps ** 2 * mats[2]).real.toarray()
            A = A[np.any(A != 0, axis=1)]
            s = np.linalg.svd(A, compute_uv=False)
            g = float(s[-1])
            rec = {"eps": eps, "K": K, "sector": "E", "gain": g, "gain_over_eps2": g / eps ** 2,
                   "next": [float(x) for x in s[::-1][1:3]], "max_imag_real_basis": imag, "wall_s": round(time.time() - t0, 1)}
            res["cases"].append(rec)
            print(json.dumps(rec), flush=True)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
