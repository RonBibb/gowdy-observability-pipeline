#!/usr/bin/env python3
"""Route B6: speed constants C_v(d, eps) from b6_maps.py output, with T1's analysis (copied t1_analyze.py, unchanged).

For every delay in the file and Kp in KPS: T1's constants() (configuration D, s = 3, theorem norms) gives C_v and the other
targets per parity class; this script adds, for the C_v maximizer y* (unit reading norm), the share of its reading energy
in each channel (dP(c), e^P dQ(c), dlambda_th(c), dlambda_th(2), dLambda(c)) and its input composition, and at eps = 0 the
direct check of the critical longitudinal column (reading norm per unit H^3 input; speed against -2 J0(2k)).

usage: python -B b6_analyze.py OUT.json KPS maps1.npz [maps2.npz ...]     (KPS like 32,64)
Environment B6_CFG=A drops dlambda_th(2) and dLambda(c) (T1's configuration A); the default is configuration D.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.special import j0

import t1_analyze as TA

CFG = os.environ.get("B6_CFG", "D")

CH = ("OP", "OQ", "Rc", "Ra", "Lc")


def v_detail(z, cls, d, Kp, s=3):
    labs = [str(x) for x in z[f"{cls}_labels"]]
    ks = np.array([TA.parse(l)[2] for l in labs])
    sel = np.nonzero(ks <= Kp)[0]
    labs = [labs[i] for i in sel]
    ks = ks[sel]
    wts = np.where(ks == 0, 1.0, (1 + ks.astype(float) ** 2) ** (s / 2) / math.sqrt(2))
    N = TA.null_basis(z[f"{cls}_defect"][sel])
    blocks = [TA.wvec(z[f"{cls}_{d}_OP"], s + 1), TA.wvec(z[f"{cls}_{d}_OQ"], s + 1), TA.wvec(z[f"{cls}_{d}_Rc"], s)]
    if CFG == "D":
        blocks += [TA.wvec(z[f"{cls}_{d}_Ra"], s), z[f"{cls}_{d}_Lc"][:, None]]
    sizes = [b.shape[1] for b in blocks]
    Afull = np.concatenate(blocks, axis=1).T[:, sel]
    A = Afull @ N
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    kern = sv < 1e-13 * sv[0]
    good = ~kern
    X = N @ Vt[good].T / sv[good]
    M = TA.wvec(z[f"{cls}_end_v"], 2).T[:, sel]
    B = M @ X
    _, cs, vt = np.linalg.svd(B, full_matrices=False)
    ystar = X @ vt[0]
    r = Afull @ ystar
    shares, o = {}, 0
    for name, sz in zip(CH[:len(sizes)], sizes):
        shares[name] = float(np.sum(r[o:o + sz] ** 2))
        o += sz
    tot = sum(shares.values())
    shares = {k: v / tot for k, v in shares.items()}
    out = {"C_v": float(cs[0]), "reading_norm_of_maximizer": float(np.linalg.norm(r)),
           "reading_channel_shares": shares, "maximizer": TA.describe(ystar, labs, wts),
           "kernel_dim_1e-13": int(kern.sum()), "sv_min": float(sv[-1]), "sv_max": float(sv[0])}
    if kern.any():
        Kb = N @ Vt[kern].T
        out["speed_on_kernel_per_unit_H3"] = float(np.linalg.svd(M @ Kb @ np.linalg.inv(
            np.linalg.qr(wts[:, None] * Kb)[1]), compute_uv=False)[0])
    return out


def column_check(z, d, k, s=3):
    """eps = 0: readings of the longitudinal cos(k th) column per unit H^3 input, and its speed coefficient."""
    labs = [str(x) for x in z["E_labels"]]
    i = labs.index(f"Pcos{k}")
    w = (1 + k * k) ** (s / 2) / math.sqrt(2)
    per = {}
    for ch, sg in (("OP", s + 1), ("OQ", s + 1), ("Rc", s), ("Ra", s)):
        per[ch] = float(np.linalg.norm(TA.wvec(z[f"E_{d}_{ch}"][i:i + 1], sg)) / w)
    per["Lc"] = float(abs(z[f"E_{d}_Lc"][i]) / w)
    dv = 2 * z["E_end_v"][i, k].real
    off = np.abs(z["E_end_v"][i]).copy()
    off[k] = 0
    return {"label": f"Pcos{k}", "reading_per_unit_H3_by_channel": per,
            "reading_per_unit_H3_total": float(math.sqrt(sum(v * v for v in per.values()))),
            "dv_mode_k": float(dv), "minus_2_J0_2k": float(-2 * j0(2 * k)),
            "dv_rel_err": float(abs(dv + 2 * j0(2 * k)) / abs(2 * j0(2 * k))), "dv_other_modes_max": float(off.max())}


def main(outp, kps, files):
    res = {"doc": __doc__.split("\n\n")[0], "runs": []}
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        rec = {"file": f, "cfg": CFG, "eps": meta["eps"], "K": meta["K"], "n": meta["n"], "rtol_read": meta["rtol_read"],
               "rtol_field": meta["rtol_field"], "delays": meta["delays"], "rows": []}
        for name, d in meta["delays"].items():
            for Kp in kps:
                if Kp > meta["K"]:
                    continue
                row = {"name": name, "d": d, "Kp": Kp, "classes": {}}
                for cls in ("E", "O"):
                    t1 = TA.constants(z, cls, name, CFG, 3, Kp)
                    det = v_detail(z, cls, name, Kp)
                    row["classes"][cls] = {"C": {F: t1["fields"]["theorem"][F]["C_F"] for F in TA.FIELDS},
                                           "C_vel": t1["C_vel"], "v_detail": det}
                cl = row["classes"]
                cmax = max(("E", "O"), key=lambda c: cl[c]["v_detail"]["C_v"])
                row["C_v"] = cl[cmax]["v_detail"]["C_v"]
                row["class_of_max"] = cmax
                row["eps_times_C_v"] = meta["eps"] * row["C_v"]
                row["C_other"] = {F: max(cl[c]["C"][F] for c in cl) for F in TA.FIELDS}
                row["C_v_t1_constants"] = max(cl[c]["C"]["v"] for c in cl)
                rec["rows"].append(row)
                print(json.dumps({"eps": meta["eps"], "name": name, "d": round(d, 12), "Kp": Kp, "C_v": row["C_v"],
                                  "eps_C_v": row["eps_times_C_v"], "cls": cmax,
                                  "shares": {k: round(v, 4) for k, v in cl[cmax]["v_detail"]["reading_channel_shares"].items()},
                                  "dom": cl[cmax]["v_detail"]["maximizer"]["dominant"][:2]}), flush=True)
        if meta["eps"] == 0.0:
            checks = {}
            for name, d in meta["delays"].items():
                for k in (2, 4, 6):
                    if f"Pcos{k}" in [str(x) for x in z["E_labels"]]:
                        checks[f"{name}_k{k}"] = column_check(z, name, k)
            rec["eps0_column_checks"] = checks
        res["runs"].append(rec)
        json.dump(res, open(outp, "w"), indent=1, default=float)
    json.dump(res, open(outp, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3:])
