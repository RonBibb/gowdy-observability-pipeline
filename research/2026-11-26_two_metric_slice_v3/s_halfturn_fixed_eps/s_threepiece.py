"""Route S, S-c: core + complement + interface for the reduced operator Pi_S E (S = odd output modes + even-mode Ra).

For a split of the inputs at K0 (core |k| <= K0, complement K0 < |k| <= K), the two-subspace inequality
    ||E(a + b)||^2 >= (1 - theta) (||E a||^2 + ||E b||^2) >= (1 - theta) min(s_core^2, s_comp^2) (||a||^2 + ||b||^2),
with theta = cos of the smallest principal angle between E(core) and E(complement), gives the combined bound
    c_comb = (1 - theta)^{1/2} min(s_core, s_comp).
This script measures s_core, s_comp, theta and c_comb (all / eps^2) on the finite band K, sector E, order-zero norms,
QR only (no Gram matrix). The complement here is finite (K0 < |k| <= K): a proxy for the infinite complement.

usage: python -B s_threepiece.py OUT.json EPS K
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


def main(out, eps, K):
    t0 = time.time()
    A, colk, colc, rowm, rowLc = B.assemble(K, eps)
    A = A.toarray()
    M = K + 2
    blk = 2 * M + 1
    nrow = A.shape[0]
    chan = np.full(nrow, "Lc", dtype=object)
    for co, name in enumerate(("OP", "OQ", "Rc", "Ra")):
        chan[co * blk:(co + 1) * blk] = name
    even = (rowm.astype(int) % 2 == 0)
    sel = (~even & ~rowLc) | (even & (chan == "Ra"))
    AS = A[sel]
    sfull = float(sl.svdvals(np.linalg.qr(AS, mode="r"))[-1] / eps ** 2)
    res = {"eps": eps, "K": K, "sigma_min_full_over_eps2": sfull, "rows": [], "doc": __doc__.split("\n\n")[0]}
    print(json.dumps({"full": sfull}), flush=True)
    for K0 in (2, 4, 8, 16, 32, 64, 128, 256):
        if K0 >= K:
            continue
        t1 = time.time()
        L = colk <= K0
        H = ~L
        QL, RL = np.linalg.qr(AS[:, L])
        QH, RH = np.linalg.qr(AS[:, H])
        s_core = float(sl.svdvals(RL)[-1] / eps ** 2)
        s_comp = float(sl.svdvals(RH)[-1] / eps ** 2)
        sphi = float(sl.svdvals(QH - QL @ (QL.T @ QH))[-1])        # sine of the smallest principal angle
        theta = math.sqrt(max(0.0, 1 - sphi ** 2))
        omt = sphi ** 2 / (1 + theta)
        comb = math.sqrt(omt) * min(s_core, s_comp)
        rec = {"K0": K0, "s_core_over_eps2": s_core, "s_comp_over_eps2": s_comp, "theta": theta, "sin_phi": sphi,
               "one_minus_theta": omt, "combined_over_eps2": comb, "wall_s": time.time() - t1}
        res["rows"].append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(res, open(out, "w"), indent=1)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
