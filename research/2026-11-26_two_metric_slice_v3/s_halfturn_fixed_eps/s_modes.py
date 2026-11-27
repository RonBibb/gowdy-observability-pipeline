"""Route S, S-a per-mode evidence: the eps-expansion remainder R(eps) - R0 - eps R1 - eps^2 R2, column by column.

Full map: route 3-4's r1_tangent.R1Tangent (nonlinear background evolved numerically with the perturbations; carrier
window kappa + j, |j| <= J, on an n-point envelope grid; kappa = 0 is the direct full-grid calculation), imported
read-only. Expansion: route 6B's r6b_expand.ModeSet (per-mode second-order hierarchy), imported read-only. Both use the
complex basis e^{ik th} with unit L2 (dth/2pi) frame velocities and route 3-4's rows (OP, OQ in H^1 already weighted by
<m>; Rc, Ra in L2; Lc only on the full grid).

For every input column (channel, k) the script reports, per eps:
  - the remainder column norm / eps^3 in the order-0 norm (rows as above, velocity L2),
  - the same in the order-3 norm (rows times <m>^3, Lc unweighted, column divided by <k>^3 for the H^3 input),
  - the largest entry / eps^3 per channel,
  - the local operator norm (largest singular value) / eps^3 of the window's interior block, both norms.
Interior columns (|j| <= J - 3) have every output offset |s| <= 5 inside the envelope grid.

usage: python -B s_modes.py OUT.json J n kappa1,kappa2,... eps1,eps2,...
"""
import json
import math
import sys
import time

import numpy as np

SH = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2"
sys.path.insert(0, f"{SH}/route34_measurements_noise")
sys.path.insert(0, f"{SH}/route6b_pi2_floor")
from r1_tangent import R1Tangent  # noqa: E402
import r6b_expand as X  # noqa: E402

D = math.pi / 2
C = 2.0 + D
CH = ("OP", "OQ", "Rc", "Ra")


def expansion_columns(labels):
    chans = [0 if c == "P" else 1 for c, k in labels]
    ks = [k for c, k in labels]
    ms = X.ModeSet(chans, ks)
    (cc, y), = X.integrate(ms, [C])
    rd = ms.readings(cc, y)
    return ms, rd


def main(out, J, n, kappas, epss):
    res = {"script": "s_modes.py", "J": J, "n": n, "d": "pi/2", "eps": epss, "cases": [],
           "doc": __doc__.split("\n\n")[0]}
    for kappa in kappas:
        t0 = time.time()
        nn = n if kappa > 0 else max(n, 4 * J + 16)
        prob0 = R1Tangent(epss[0], kappa, J, nn)
        labels = prob0.labels
        ms, rd = expansion_columns(labels)
        t_exp = time.time() - t0
        kb = prob0.kb
        mout = kappa + kb
        wout = np.sqrt(1.0 + mout.astype(float) ** 2)
        case = {"kappa": kappa, "n_grid": nn, "inputs": [f"{c}{k}" for c, k in labels], "expansion_s": round(t_exp, 1),
                "per_eps": []}
        for eps in epss:
            t1 = time.time()
            prob = R1Tangent(eps, kappa, J, nn)
            (cc, y), = list(prob.integrate([C]))
            rows, tail = prob.observe(cc, y)
            rem = {}
            for ch in CH:
                E = np.array(rows[ch], dtype=complex).copy()
                for i in range(len(labels)):
                    k = ms.ks[i]
                    for s_i, s in enumerate(X.S):
                        m = k + s
                        idx = np.nonzero(mout == m)[0]
                        if len(idx) == 0:
                            continue
                        val = rd[ch][0][i, s_i] + eps * rd[ch][1][i, s_i] + eps ** 2 * rd[ch][2][i, s_i]
                        E[i, idx[0]] -= val
                rem[ch] = E
            if kappa == 0:
                Lc = np.array(rows["Lc"][:, 0], dtype=complex)
                Lexp = np.array([rd["Lc"][0][i] + eps * rd["Lc"][1][i] + eps ** 2 * rd["Lc"][2][i]
                                 for i in range(len(labels))])
                remL = Lc - Lexp
            else:
                remL = np.zeros(len(labels), dtype=complex)
            e3 = eps ** 3
            cols = []
            kin = np.array([k for c, k in labels])
            win3 = (1.0 + kin.astype(float) ** 2) ** 1.5
            # stacked remainder matrices (outputs x inputs), order 0 and order 3
            W0 = np.concatenate([rem[ch].T for ch in CH] + [remL[None, :]], axis=0) / e3
            w3rows = np.concatenate([wout ** 3 for _ in CH] + [np.ones(1)])
            W3 = (W0 * w3rows[:, None]) / win3[None, :]
            for i, (c, k) in enumerate(labels):
                cols.append({"input": f"{c}{k}", "k": int(k), "interior": bool(abs(k - kappa) <= J - 3),
                             "col_norm0_over_eps3": float(np.linalg.norm(W0[:, i])),
                             "col_norm3_over_eps3": float(np.linalg.norm(W3[:, i])),
                             "max_entry_over_eps3": {ch: float(np.max(np.abs(rem[ch][i]))) / e3 for ch in CH}})
            inter = np.array([abs(k - kappa) <= J - 3 for c, k in labels])
            s0 = float(np.linalg.svd(W0[:, inter], compute_uv=False)[0]) if inter.any() else None
            s3 = float(np.linalg.svd(W3[:, inter], compute_uv=False)[0]) if inter.any() else None
            rec = {"eps": eps, "tail": tail, "wall_s": round(time.time() - t1, 1),
                   "max_col_norm0_over_eps3": max(x["col_norm0_over_eps3"] for x in cols if x["interior"]),
                   "max_col_norm3_over_eps3": max(x["col_norm3_over_eps3"] for x in cols if x["interior"]),
                   "window_opnorm0_over_eps3": s0, "window_opnorm3_over_eps3": s3,
                   "max_entry_over_eps3": {ch: max(x["max_entry_over_eps3"][ch] for x in cols) for ch in CH},
                   "columns": cols}
            case["per_eps"].append(rec)
            print(json.dumps({"kappa": kappa, "eps": eps, "maxcol0": round(rec["max_col_norm0_over_eps3"], 6),
                              "maxcol3": round(rec["max_col_norm3_over_eps3"], 6),
                              "op0": round(s0, 6), "op3": round(s3, 6),
                              "entries": {k: round(v, 6) for k, v in rec["max_entry_over_eps3"].items()},
                              "tail": tail, "wall": rec["wall_s"]}), flush=True)
        if len(epss) >= 2:
            a, b = case["per_eps"][0], case["per_eps"][1]
            case["scaling_ratio_col_norm0"] = [
                (cb["col_norm0_over_eps3"] * epss[1] ** 3) / max(ca["col_norm0_over_eps3"] * epss[0] ** 3, 1e-300)
                for ca, cb in zip(a["columns"], b["columns"])]
            case["eps_ratio_cubed"] = (epss[1] / epss[0]) ** 3
        res["cases"].append(case)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), [int(x) for x in a[4].split(",")], [float(x) for x in a[5].split(",")])
