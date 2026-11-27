"""Check: replacing the full linearized q and Pi_inf maps by the exact eps = 0 maps F_0 (dq_k = -e^{-1/5} sin(2k)/k f_Q,k,
dPi_k = -2 e^{1/5} cos(2k) f_Q,k, Q velocity only) changes C_q and C_Pi by how much, on the same readings?
If small at large eps K, the explicit F_0 can be applied to high-frequency directions beyond the computed bands.

usage: python -B t1_f0_check.py OUT.json maps1.npz [...]
"""
import json
import math
import sys

import numpy as np

import t1_analyze as T

E15 = math.exp(0.2)


def f0_matrix(labs, F, L, order):
    """Exact eps = 0 target rows (weighted real vectors, same layout as t1_analyze.wvec) for real basis inputs."""
    m = len(labs)
    coef = np.zeros((m, L), dtype=complex)
    for i, lab in enumerate(labs):
        c, trig, k = T.parse(lab)
        if c != "Q":
            continue
        if F == "q":
            a = -2 / E15 if k == 0 else -math.sin(2 * k) / k / E15
        else:
            a = -2 * E15 * math.cos(2 * k)
        if k == 0:
            coef[i, 0] = a
        elif trig == "cos":
            coef[i, k] = a / 2
        else:
            coef[i, k] = -1j * a / 2
    return T.wvec(coef, order).T


def main(out, files):
    res = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        for d in ("pi4", "pi2"):
            for cls in ("E", "O"):
                labs_all = [str(x) for x in z[f"{cls}_labels"]]
                ks = np.array([T.parse(l)[2] for l in labs_all])
                for Kp in [x for x in (32, 64, 128, 256) if x <= meta["K"]]:
                    sel = np.nonzero(ks <= Kp)[0]
                    labs = [labs_all[i] for i in sel]
                    N = T.null_basis(z[f"{cls}_defect"][sel])
                    A = T.reading_matrix(z, cls, d, "D", 3)[:, sel] @ N
                    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
                    X = N @ Vt.T / sv
                    row = {"eps": meta["eps"], "K": meta["K"], "d": d, "cls": cls, "Kp": Kp}
                    for F, o in (("q", 3), ("Pi", 1)):
                        Mf = T.wvec(z[f"{cls}_end_{F}"], o).T[:, sel]
                        L = z[f"{cls}_end_{F}"].shape[1]
                        M0 = f0_matrix(labs, F, L, o)
                        cf = float(np.linalg.svd(Mf @ X, compute_uv=False)[0])
                        c0 = float(np.linalg.svd(M0 @ X, compute_uv=False)[0])
                        cd = float(np.linalg.svd((Mf - M0) @ X, compute_uv=False)[0])
                        row[F] = {"C_full": cf, "C_eps0_map": c0, "rel_diff": abs(cf - c0) / cf,
                                  "C_of_difference_map": cd}
                    res.append(row)
                    print(json.dumps(row), flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
