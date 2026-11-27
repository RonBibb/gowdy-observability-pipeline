"""Speed estimate at fixed amplitude: band-resolved constants for dv in H^2 by the full two-metric readings (D, s = 3).

For each maps file and delay:
- band constants: inputs restricted to K1 <= |k| <= K (all components, both classes; constraint restricted to the band):
  C_v^{[K1,K]}, the same for P-only and Q-only inputs, and the velocity constants C_vel(H^2), C_vel(H^3) on the band;
- per-mode symbol: each basis velocity alone (class E and O): speed response ||dv||_{H^2}/||f||_{H^3}, reading
  ||dO||/||f||_{H^3}, their ratio; P inputs compared with the exact eps = 0 values (dv = -2 J0(2k) f, readings from
  dP(c) = pi (J0(2k) Y0(kc) - Y0(2k) J0(kc)) f); Q inputs give the O(eps) transverse-to-speed coupling.
usage: python -B t1_speed_bands.py OUT.json maps1.npz [...]
"""
import json
import math
import sys

import numpy as np
from scipy.special import j0, y0

import t1_analyze as T


def band_constants(z, cls, d, K1, K2, comp=None):
    labs = [str(x) for x in z[f"{cls}_labels"]]
    ks = np.array([T.parse(l)[2] for l in labs])
    cs = np.array([T.parse(l)[0] for l in labs])
    mask = (ks >= K1) & (ks <= K2)
    if comp:
        mask &= cs == comp
    sel = np.nonzero(mask)[0]
    if len(sel) == 0:
        return None
    ksel = ks[sel]
    N = T.null_basis(z[f"{cls}_defect"][sel])
    A = T.reading_matrix(z, cls, d, "D", 3)[:, sel] @ N
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    good = sv > 1e-13 * sv[0]
    X = N @ Vt[good].T / sv[good]
    Mv = T.wvec(z[f"{cls}_end_v"], 2).T[:, sel]
    u, cv, vt = np.linalg.svd(Mv @ X, full_matrices=False)
    y = X @ vt[0]
    out = {"C_v": float(cv[0]), "n_inputs": int(len(sel))}
    for sig in (2, 3):
        w = np.where(ksel == 0, 1.0, (1 + ksel.astype(float) ** 2) ** (sig / 2) / math.sqrt(2))
        R = np.linalg.qr(w[:, None] * N)[1]
        g = np.linalg.svd(A @ np.linalg.inv(R), compute_uv=False)[-1]
        out[f"C_vel_H{sig}"] = float(1 / g)
    w3 = np.where(ksel == 0, 1.0, (1 + ksel.astype(float) ** 2) ** 1.5 / math.sqrt(2))
    e = (w3 * y) ** 2
    e /= e.sum()
    out["maximizer_k_centroid"] = float((e * ksel).sum())
    out["maximizer_P_fraction"] = float(e[cs[sel] == "P"].sum())
    return out


def per_mode(z, cls, d, c):
    labs = [str(x) for x in z[f"{cls}_labels"]]
    A = T.reading_matrix(z, cls, d, "D", 3)
    Mv = T.wvec(z[f"{cls}_end_v"], 2).T
    rows = []
    for i, lab in enumerate(labs):
        comp, trig, k = T.parse(lab)
        if k == 0:
            continue
        w3 = (1 + k * k) ** 1.5 / math.sqrt(2)
        rd = float(np.linalg.norm(A[:, i])) / w3
        sp = float(np.linalg.norm(Mv[:, i])) / w3
        row = {"comp": comp, "k": k, "speed_per_H3": sp, "reading_per_H3": rd, "ratio": sp / rd}
        if comp == "P":
            dPc = math.pi * (j0(2 * k) * y0(k * c) - y0(2 * k) * j0(k * c))
            rd0 = math.sqrt((1 + k * k) ** 4 + (1 + k * k) ** 3 * k * k) * abs(dPc) / (1 + k * k) ** 1.5
            sp0 = 2 * abs(j0(2 * k)) * (1 + k * k) / (1 + k * k) ** 1.5
            row.update({"speed_eps0": sp0, "reading_eps0": rd0, "ratio_eps0": sp0 / rd0})
        rows.append(row)
    return rows


def main(out, files):
    res = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        K = meta["K"]
        for d, dd in (("pi2", math.pi / 2), ("pi4", math.pi / 4)):
            rec = {"file": f, "eps": meta["eps"], "K": K, "d": d, "bands": [], "per_mode": {}}
            for K1 in [x for x in (0, 2, 4, 8, 16, 32, 64, 96, 128, 192) if x < K]:
                row = {"K1": K1, "K2": K}
                for comp in (None, "P", "Q"):
                    vals = [band_constants(z, cls, d, K1, K, comp) for cls in ("E", "O")]
                    vals = [v for v in vals if v]
                    key = comp or "all"
                    row[key] = {"C_v": max(v["C_v"] for v in vals),
                                "C_vel_H2": max(v["C_vel_H2"] for v in vals),
                                "C_vel_H3": max(v["C_vel_H3"] for v in vals),
                                "maximizer": max(vals, key=lambda v: v["C_v"])}
                rec["bands"].append(row)
                print(json.dumps({"eps": meta["eps"], "K": K, "d": d, "K1": K1,
                                  "C_v": {k: round(row[k]["C_v"], 5) for k in ("all", "P", "Q")},
                                  "C_vel_H2_all": round(row["all"]["C_vel_H2"], 3),
                                  "kc": round(row["all"]["maximizer"]["maximizer_k_centroid"], 2)}), flush=True)
            for cls in ("E", "O"):
                rec["per_mode"][cls] = per_mode(z, cls, d, 2 + dd)
            res.append(rec)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
