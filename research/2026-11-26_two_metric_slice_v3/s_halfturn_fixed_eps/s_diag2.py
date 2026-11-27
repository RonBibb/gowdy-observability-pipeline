"""Route S, diagnostic control (coordinator item 2): where does the order-three reading norm of a saved input accumulate,
on the full map and on the expansion?

For one saved input (the surrogate maximizer, vec_K2048_e*.npz) and for a pure k = 2 input (P cos 2th, unit L2) on the
same n = 4192 grid, the squared order-three reading norm is broken down by channel (OP, OQ, Rc, Ra, Lc) and by output
frequency m, and summed below and above the cutoff m <= 64:
  expansion: 6B's R0 + eps R1 + eps^2 R2 (T1's assembler), reweighted to order three;
  full map:  T1's T1System through s_packets.integrate_raw, (a) as one input at the default tolerances (the setting of
             the contaminated runs) and (b) at 1e6 times the amplitude (linearity), which makes atol negligible.
For the maximizer the full-map arrays come from the scaled split run (S_SPLIT_RAW file).

usage: python -B s_diag2.py OUT.json EPS
"""
import json
import math
import sys
import time

import numpy as np
import scipy.sparse as sp

V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets")
sys.path.insert(0, f"{V3}/s_halfturn_fixed_eps")
import t1_big_speed as B  # noqa: E402
import s_packets as SP  # noqa: E402

S = "/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/s"
CH = ("OP", "OQ", "Rc", "Ra")
CUT = 64


def breakdown_full(R):
    out = {}
    for ch in CH:
        c = np.asarray(R[ch])
        L = len(c)
        m = np.arange(L - 1).astype(float)
        w = (1 + m * m) ** ((4 if ch in ("OP", "OQ") else 3) / 2)
        e = np.abs(c[:L - 1]) ** 2 * w ** 2
        e[1:] *= 2
        out[ch] = {"m<=64": float(e[:CUT + 1].sum()), "m>64": float(e[CUT + 1:].sum()), "argmax_m_above": int(CUT + 1 + np.argmax(e[CUT + 1:])) if L - 1 > CUT + 1 else None}
    out["Lc"] = {"m<=64": float(np.asarray(R["Lc"]).real ** 2), "m>64": 0.0}
    out["total"] = float(sum(v["m<=64"] + v["m>64"] for v in out.values() if isinstance(v, dict)))
    return out


def breakdown_exp(r, rowm, rowLc, M):
    out = {}
    blk = 2 * M + 1
    for co, ch in enumerate(CH):
        seg = slice(co * blk, (co + 1) * blk)
        e = r[seg] ** 2
        mm = rowm[seg]
        out[ch] = {"m<=64": float(e[mm <= CUT].sum()), "m>64": float(e[mm > CUT].sum())}
    out["Lc"] = {"m<=64": float(r[-1] ** 2), "m>64": 0.0}
    out["total"] = float(sum(v["m<=64"] + v["m>64"] for v in out.values() if isinstance(v, dict)))
    return out


def main(out, eps):
    t0 = time.time()
    z = np.load(f"{S}/vec_K2048_e{eps}.npz")
    colk, colc, y = z["colk"], z["colc"], z["y_max"]
    A0, ck, cc, rowm, rowLc = B.assemble(2048, float(eps))
    A3 = sp.diags(np.where(rowLc, 1.0, (1 + rowm ** 2) ** 1.5)) @ A0
    M = 2050
    res = {"eps": float(eps), "cutoff_m": CUT, "doc": __doc__.split("\n\n")[0]}
    res["maximizer"] = {"expansion": breakdown_exp(A3 @ y, rowm, rowLc, M)}
    import os
    rawp = f"{S}/raw_max_split64_cut16_e{eps}.npz"
    if os.path.exists(rawp):
        raw = np.load(rawp)
        res["maximizer"]["full_split64_cut80"] = breakdown_full({ch: raw[ch] for ch in CH + ("Lc",)})
    else:
        res["maximizer"]["full_scaled_split_missing"] = rawp
    # pure k = 2 input, P cos 2th (unit L2 column 2*2-1 = 3), same grid as the maximizer runs
    n = 4192
    e2 = np.zeros(len(colk))
    e2[3] = 1.0
    assert colk[3] == 2 and colc[3] == "P"
    res["pure_k2"] = {"expansion": breakdown_exp(A3 @ e2, rowm, rowLc, M)}
    fP, fQ = SP.grids(colk, colc, e2, n)
    for tag, scale in (("full_default_tolerance", 1.0),):
        t1 = time.time()
        r = SP.integrate_raw(scale * fP, scale * fQ, float(eps))
        R = {ch: np.asarray(r[ch]) / scale for ch in CH}
        R["Lc"] = r["Lc"] / scale
        res["pure_k2"][tag] = breakdown_full(R)
        res["pure_k2"][tag]["wall_s"] = time.time() - t1
        print(json.dumps({"case": tag, "total": res["pure_k2"][tag]["total"],
                          "above_cut": {ch: res["pure_k2"][tag][ch]["m>64"] for ch in CH}}), flush=True)
    for case in ("maximizer", "pure_k2"):
        ex = res[case]["expansion"]["total"]
        for k, v in res[case].items():
            if k != "expansion" and isinstance(v, dict):
                v["norm_over_expansion_norm"] = math.sqrt(v["total"] / ex)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({c: {k: ((v["total"], v.get("norm_over_expansion_norm")) if isinstance(v, dict) else v)
                          for k, v in res[c].items()} for c in ("maximizer", "pure_k2")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
