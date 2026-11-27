"""Route S, S-b: the Gram-split cross term theta(K0) = ||G_LL^{-1/2} G_LH G_HH^{-1/2}|| on resolved bands.

theta(K0) is the cosine of the smallest principal angle between the reading ranges of the low inputs (|k| <= K0) and the
high inputs (K0 < |k| <= K); it does not depend on how the input columns are normalized. Computed stably as
sin(phi_min) = sigma_min((I - Q_L Q_L^T) Q_H) with orthonormal bases from QR (no Gram matrix is formed), and reported as
1 - theta and 1/(1 - theta), the factor in T1's bound C_v^2 <= max(C_L^2, C_H^2)(1 + c)/(1 - theta).
Order-three reading norm (T1). Sources: (a) T1's full-linearization maps (class E), (b) 6B's sector-E expansion
assembled by T1's t1_big_speed.assemble (imported read-only). Also reported: the input achieving the angle (its P
fraction and k centroid), to show which direction straddles the split.

usage: python -B s_theta.py OUT.json maps:<npz>:<K> ... expansion:<eps>:<K>
"""
import json
import math
import sys

import numpy as np
import scipy.linalg as sl

V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets")
R2 = math.sqrt(2.0)


def wvec(coef, sigma):
    L = coef.shape[1]
    k = np.arange(L).astype(float)
    w = (1 + k * k) ** (sigma / 2)
    return np.concatenate([coef[:, :1].real * w[0], R2 * coef[:, 1:L - 1].real * w[1:L - 1],
                           R2 * coef[:, 1:L - 1].imag * w[1:L - 1]], axis=1)


def theta_split(A, colk, colc, K0s):
    out = []
    for K0 in K0s:
        L = colk <= K0
        H = ~L
        QL, _ = np.linalg.qr(A[:, L])
        QH, RH = np.linalg.qr(A[:, H])
        Rm = QH - QL @ (QL.T @ QH)
        U, s, Vt = np.linalg.svd(Rm, full_matrices=False)
        smin = float(s[-1])
        # high-side input achieving the angle (coordinates in the original columns)
        yH = sl.solve_triangular(RH, Vt[-1])
        e = yH ** 2 / np.sum(yH ** 2)
        kk, cc = colk[H], colc[H]
        one_minus = 1 - math.sqrt(max(0.0, 1 - smin ** 2))
        out.append({"K0": int(K0), "sin_phi_min": smin, "one_minus_theta": one_minus,
                    "inv_one_minus_theta": (1 / one_minus) if one_minus > 0 else math.inf,
                    "high_side_input_P_fraction": float(e[cc == "P"].sum()), "high_side_input_k_centroid": float((e * kk).sum())})
        print(json.dumps(out[-1]), flush=True)
    return out


def from_maps(path, K, K0s):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    labs = [str(x) for x in z["E_labels"]]
    colc = np.array([l[0] for l in labs])
    colk = np.array([int(l[4:]) for l in labs])
    sel = colk <= K
    A = np.concatenate([wvec(z["E_pi2_OP"], 4), wvec(z["E_pi2_OQ"], 4), wvec(z["E_pi2_Rc"], 3), wvec(z["E_pi2_Ra"], 3),
                        z["E_pi2_Lc"][:, None].real], axis=1).T[:, sel]
    return meta["eps"], A, colk[sel], colc[sel]


def from_expansion(eps, K):
    import scipy.sparse as sp
    import t1_big_speed as B
    A0, colk, colc, rowm, rowLc = B.assemble(K, eps)
    w3row = np.where(rowLc, 1.0, (1 + rowm ** 2) ** 1.5)
    A3 = (sp.diags(w3row) @ A0).toarray()
    return A3, colk, colc


def main(out, specs):
    res = {"doc": __doc__.split("\n\n")[0], "cases": []}
    for sp_ in specs:
        kind, a1, a2 = sp_.split(":")
        K = int(a2)
        K0s = [x for x in (4, 8, 16, 32, 64, 128, 256, 512, 1024) if x < K]
        if kind == "maps":
            eps, A, colk, colc = from_maps(a1, K, K0s)
        else:
            eps = float(a1)
            A, colk, colc = from_expansion(eps, K)
        print(json.dumps({"source": sp_, "eps": eps, "K": K, "shape": list(A.shape)}), flush=True)
        res["cases"].append({"source": sp_, "eps": eps, "K": K, "rows": theta_split(A, colk, colc, K0s)})
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
