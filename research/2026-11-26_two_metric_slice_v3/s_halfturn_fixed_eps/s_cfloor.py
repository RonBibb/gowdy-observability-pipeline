"""Route S, S-c route: which reading channels carry the floor of the expanded operator at d = pi/2?

For a row subset S of the expanded readings E = R0 + eps R1 + eps^2 R2 (6B's expansion, sector E, order-zero norms,
assembled by T1's t1_big_speed.assemble, imported read-only), sigma_min(Pi_S E) <= sigma_min(E), so a certified lower
bound for a subset is a certified floor for E, and for the full map once S-a's 997.7 eps^3 is subtracted. This script
measures sigma_min(Pi_S E) on the band |k| <= K for:
  all            every row (control: 6B's 5.4197e-7 = 6.022 eps^2 at 3e-4, K = 2048)
  odd+evenRa     all rows on odd output modes, plus the Ra rows on even output modes
  odd+evenRa+P   the above plus the even-mode OP and Rc rows
  no_even_Rc     every row except the even-mode Rc rows
  no_even_Ra     every row except the even-mode Ra rows
  no_even_OQ_Lc  every row except the even-mode OQ rows and Lc
Numerics: Householder QR of the row subset (no Gram matrix), then the singular values of R; the weakest input's makeup.

usage: python -B s_cfloor.py OUT.json EPS K [E|O]
"""
import json
import math
import sys
import time

import numpy as np
import scipy.linalg as sl

V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets")
import t1_big_speed as B  # noqa: E402


def assemble_O(K, eps):
    """Sector O (P sin k, Q cos k), same construction as T1's t1_big_speed.assemble (sector E) with the sector-O column
    weights: P sin k = (-i e^{ik th} + i e^{-ik th})/sqrt2, Q cos k = (e^{ik th} + e^{-ik th})/sqrt2, Q cos 0 = 1."""
    import scipy.sparse as sp
    R2 = math.sqrt(0.5)
    S = np.arange(-2, 3)
    z = np.load(f"{B.SC}/exp_K1024_pi2.npz")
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
        for f in B.CHUNKS:
            c = np.load(f)
            chans, ks = c["chans"], c["ks"]
            for j in range(3):
                for co, name in enumerate(("OP", "OQ", "Rc", "Ra")):
                    arr = c[f"{name}{j}"]
                    for s_i, s_ in enumerate(S):
                        for i in np.nonzero(arr[:, s_i])[0]:
                            add(j, co, int(ks[i] + s_), int(chans[i]), int(ks[i]), arr[i, s_i])
                Lc = c["Lc"][:, j]
                for i in np.nonzero(Lc)[0]:
                    add(j, 4, 0, int(chans[i]), int(ks[i]), Lc[i])
    M = K + 2

    def col_index(ci, k):
        return 0 if k == 0 else (2 * k - 1 if ci == 0 else 2 * k)
    ncol = 2 * K + 1
    colk = np.array([0] + [k for k in range(1, K + 1) for _ in (0, 1)])
    colc = np.array(["Q"] + [c for k in range(1, K + 1) for c in ("P", "Q")])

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
                if ak == 0:
                    continue
                w = (-1j * R2) if k > 0 else (1j * R2)
            else:
                w = 1.0 if ak == 0 else R2
            col = col_index(1 - ci if ak == 0 else ci, ak) if ak > 0 else 0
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
    imag = float(abs(A.imag).max()) if A.nnz else 0.0
    return A.real.tocsr(), colk, colc, rowm, rowLc, imag


def main(out, eps, K, sector="E"):
    t0 = time.time()
    if sector == "E":
        A, colk, colc, rowm, rowLc = B.assemble(K, eps)
        imag = None
    else:
        A, colk, colc, rowm, rowLc, imag = assemble_O(K, eps)
    A = A.toarray()
    M = K + 2
    nrow = A.shape[0]
    blk = 2 * M + 1
    chan = np.full(nrow, "Lc", dtype=object)
    for co, name in enumerate(("OP", "OQ", "Rc", "Ra")):
        chan[co * blk:(co + 1) * blk] = name
    even = (rowm.astype(int) % 2 == 0)
    subsets = {
        "all": np.ones(nrow, bool),
        "odd+evenRa": (~even & ~rowLc) | (even & (chan == "Ra")),
        "odd+evenRa+P": (~even & ~rowLc) | (even & np.isin(chan, ["Ra", "OP", "Rc"])),
        "no_even_Rc": ~(even & (chan == "Rc")),
        "no_even_Ra": ~(even & (chan == "Ra")),
        "no_even_OQ_Lc": ~((even & (chan == "OQ")) | rowLc),
    }
    res = {"eps": eps, "K": K, "sector": sector, "max_imag_part_dropped": imag, "assembly_s": time.time() - t0, "rows": [],
           "doc": __doc__.split("\n\n")[0]}
    for name, sel in subsets.items():
        t1 = time.time()
        R = np.linalg.qr(A[sel], mode="r")
        U, s, Vt = sl.svd(R, full_matrices=False)
        x = Vt[-1]
        e = x ** 2
        rec = {"subset": name, "n_rows": int(sel.sum()), "sigma_min": float(s[-1]), "sigma_min_over_eps2": float(s[-1] / eps ** 2),
               "sigma_2_over_eps2": float(s[-2] / eps ** 2),
               "weakest_P_fraction": float(e[colc == "P"].sum()), "weakest_k_centroid": float((e * colk).sum()),
               "weakest_even_fraction": float(e[colk % 2 == 0].sum()),
               "check_direct_norm": float(np.linalg.norm(A[sel] @ x) / eps ** 2), "wall_s": time.time() - t1}
        res["rows"].append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "E")
