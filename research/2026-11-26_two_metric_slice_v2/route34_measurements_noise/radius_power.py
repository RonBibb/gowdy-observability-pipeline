"""Route 4.3 band check: the bilinear norm of D^2F(0) at larger bands without forming the full tensor.

D^2F is symmetric in its two slots, so for a direction y the matrix B(., y) = B(y, .) is the central difference
(DF(delta y) - DF(-delta y)) / (2 delta) (two Jacobian builds). Alternating maximization: x = top right singular vector of
B(., y), then y = x, and so on; ||B(x, y)|| is attained by explicit unit vectors, so every iterate is a valid lower bound
for the band-K bilinear norm. Norms and weights as in local_radius.py (s = 1). A start can be a saved velocity field
(warm start from a smaller band, embedded exactly since the band-K basis contains it); the final direction is saved.

usage: python -B radius_power.py K n CONFIG iters OUT_JSON [start_npz|-] [save_npz]
"""
import json
import sys
import time

import numpy as np

import local_radius as LR


def main(K, n, cf, iters, out, start=None, save=None):
    t0 = time.time()
    cj0 = LR.jac(K, n, None)
    Mih, Mh = LR.h1_sqrt_inv(cj0)
    W = LR.weights(cj0, cf)
    A0 = W[:, None] * cj0.matrix(cf) @ Mih
    nu = cj0.n_unknowns
    b_K = float(np.linalg.svd(A0, compute_uv=False)[-1])
    delta = 1e-4

    def Bmat(y):
        vp = cj0.expand(Mih @ (delta * y))
        jp = LR.jac(K, n, vp)
        jm = LR.jac(K, n, -vp)
        return (W[:, None] * (jp.matrix(cf) - jm.matrix(cf)) @ Mih) / (2 * delta)

    starts = {}
    if start:
        field = np.load(start)["y_field"]
        u = cj0.coords(field)
        y = Mh @ u
        starts["warm"] = y / np.linalg.norm(y)
    rng = np.random.default_rng(5)
    starts["random0"] = rng.standard_normal(nu)
    rec = {"K": K, "n": n, "config": cf, "unknowns": nu, "b_K": b_K, "start_file": start, "runs": {}}
    best, best_y = 0.0, None
    for name, y in starts.items():
        y = y / np.linalg.norm(y)
        hist = []
        n_it = iters if name == "warm" or not start else max(10, iters // 4)
        for it in range(n_it):
            M = Bmat(y)
            _, s, Vt = np.linalg.svd(M, full_matrices=False)
            hist.append(float(s[0]))
            y = Vt[0]
            print(json.dumps({"start": name, "it": it, "value": float(s[0]), "t": round(time.time() - t0, 1)}),
                  flush=True)
            if it >= 5 and abs(hist[-1] - hist[-2]) < 1e-6 * hist[-1]:
                break
        rec["runs"][name] = {"history": hist, "attained": hist[-1], "iterations": len(hist)}
        if hist[-1] > best:
            best, best_y = hist[-1], y
        json.dump(rec, open(out, "w"), indent=1)
    rec["attained_max"] = best
    if save:
        np.savez(save, y_field=cj0.expand(Mih @ best_y), K=K, n=n, config=cf, value=best)
        rec["saved_direction"] = save
    # check the direct variation along the best direction at finite radii
    rec["variation_ratio_best_direction"] = {}
    for r in (1e-3, 1e-2, 1e-1):
        v = cj0.expand(Mih @ (r * best_y))
        dv = W[:, None] * (LR.jac(K, n, v).matrix(cf) - cj0.matrix(cf)) @ Mih
        rec["variation_ratio_best_direction"][str(r)] = float(np.linalg.norm(dv, 2)) / r
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), int(a[2]), a[3], int(a[4]), a[5], None if len(a) < 7 or a[6] == "-" else a[6],
         a[7] if len(a) > 7 else None)
