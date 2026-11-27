"""Route 6B control: entrywise comparison of the expansion R0 + eps R1 + eps^2 R2 with route 3-4's full tangent map
(r1_tangent.py: nonlinear background evolved numerically, full grid), at K = J and d given; residual must scale like eps^3.

usage: python -B r6b_fullcheck.py J n d OUT.json eps1 eps2 ...
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, "../route34_measurements_noise")
sys.path.insert(0, ".")
from r1_tangent import R1Tangent          # noqa: E402
import r6b_expand as X                    # noqa: E402


def full_rows(eps, J, n, c):
    prob = R1Tangent(eps, 0, J, n)
    (cc, y), = list(prob.integrate([c]))
    rows, tail = prob.observe(cc, y)
    kb = prob.kb
    return prob, rows, kb, tail


def main(J, n, d, out, epss):
    t0 = time.time()
    c = 2.0 + d
    R, meta = X.assemble(J, d, verbose=False)
    M = meta["M"]
    nm = 2 * M + 1
    rec = {"J": J, "n": n, "d": d, "cases": []}
    for eps in epss:
        prob, rows, kb, tail = full_rows(eps, J, n, c)
        Rexp = [R[0], R[0] + eps * R[1], R[0] + eps * R[1] + eps ** 2 * R[2]]
        # assemble the full map in the expansion's row/column layout
        F = np.zeros_like(R[0])
        for i, (ch, k) in enumerate(prob.labels):
            col = (0 if ch == "P" else 2 * J + 1) + k + J
            for blk, name in enumerate(("OP", "OQ", "Rc")):
                for idx, m in enumerate(kb):
                    if abs(m) <= M:
                        F[blk * nm + m + M, col] = rows[name][i, idx]
            F[3 * nm, col] = rows["Lc"][i, 0]
            for idx, m in enumerate(kb):
                if abs(m) <= M:
                    F[3 * nm + 1 + m + M, col] = rows["Ra"][i, idx]
        res = [float(np.max(np.abs(F - Re))) for Re in Rexp]
        outside = 0.0
        for name in ("OP", "OQ", "Rc"):
            mask = np.abs(kb) > M
            outside = max(outside, float(np.max(np.abs(rows[name][:, mask]))))
        rec["cases"].append({"eps": eps, "max_abs_resid_order0": res[0], "order1": res[1], "order2": res[2],
                             "max_full_entry_outside_|m|<=K+2": outside, "full_tail": tail})
        print(json.dumps(rec["cases"][-1]), flush=True)
    if len(epss) >= 2:
        r = rec["cases"]
        rec["ratio_order2_resid"] = r[-1]["order2"] / r[0]["order2"]
        rec["eps_ratio"] = epss[-1] / epss[0]
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), int(a[2]), float(eval(a[3], {"pi": math.pi})), a[4], [float(x) for x in a[5:]])
