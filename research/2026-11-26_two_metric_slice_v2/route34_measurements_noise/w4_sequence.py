"""Wave 4: an explicit admissible weak sequence at d = pi/2 for both full metrics (configuration D).

g_w(theta) = N_w * sum over the two points theta0 = +-pi/2 of psi'((theta - theta0)/w), psi(s) = exp(-s^2/2),
periodized: pi-periodic, odd in theta, unit L^2. Fourier coefficients (exact): c_k = i N k (-1)^(k/2) exp(-(k w)^2/2)
for even k, 0 for odd k. Oddness makes int g e^{P(a)} Q_theta(a) = 0 exactly (e^{P(a)} Q_theta(a) = e^{1/5 + eps cos th}
eps cos th is even), so f = (0, g_w) satisfies the momentum constraint at the fixed initial position.
The weak direction is f_w = (eps h_w, g_w): h_w is the least-squares P-velocity correction (all P modes |k| <= K, kept on
the constraint subspace) that removes the dP(c) induced at first order by the background coupling.
Readings: configuration D rows in route 1's norms (OP, OQ in H^1; dlambda_theta(c), dlambda_theta(a) in L^2; dLambda(c)),
from the saved tangent rows at d = pi/2 (w4_scan.py local ... SAVE_NPZ).

usage: python -B w4_sequence.py OUT_JSON rows1.npz [rows2.npz ...]
"""
import json
import math
import sys

import numpy as np

CH = {"D": ("OP", "OQ", "Rc", "Lc", "Ra"), "A": ("OP", "OQ", "Rc")}


def load(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def matrix(z, cf):
    blocks = []
    for ch in CH[cf]:
        if ch == "Lc":
            blocks.append(z["Lc"].T)
        else:
            blocks.append(z[ch].T)
    return np.concatenate(blocks, axis=0)


def channel_norms(z, x):
    out = {}
    for ch in ("OP", "OQ", "Rc", "Lc", "Ra"):
        M = z["Lc"].T if ch == "Lc" else z[ch].T
        out[ch] = float(np.linalg.norm(M @ x))
    return out


def null_space(row):
    v = np.conj(row)[:, None] / np.linalg.norm(row)
    Q, _ = np.linalg.qr(np.concatenate([v, np.eye(len(row))], axis=1))
    return Q[:, 1:len(row)]


def main(out, files):
    res = {"construction": __doc__.split("\n\n")[0], "files": []}
    for f in files:
        z = load(f)
        eps, K, d = float(z["eps"]), int(z["K"]), float(z["d"])
        labels = [str(s) for s in z["labels"]]
        comp = np.array([s[0] for s in labels])
        kin = np.array([int(s[1:]) for s in labels])
        defect = z["defect"]
        isP = comp == "P"
        rec = {"file": f, "eps": eps, "K": K, "d": d, "seq": []}
        Ms = {cf: matrix(z, cf) for cf in CH}
        Nfull = null_space(defect)
        for cf in CH:
            s = np.linalg.svd(Ms[cf] @ Nfull, compute_uv=False)
            rec[f"global_min_{cf}"] = float(s[-1])
        P_idx = np.nonzero(isP)[0]
        NP = null_space(defect[P_idx])                 # admissible P-only corrections
        for w in (0.4, 0.28, 0.2, 0.14, 0.1, 0.07, 0.05):
            x = np.zeros(len(labels), dtype=complex)
            for i, (c, k) in enumerate(zip(comp, kin)):
                if c == "Q" and k % 2 == 0 and k != 0:
                    x[i] = 1j * k * (-1) ** (abs(k) // 2) * math.exp(-(k * w) ** 2 / 2)
            x /= np.linalg.norm(x)
            tail = float(math.exp(-(K * w) ** 2 / 2) * K)
            row = {"w": w, "truncation_tail_estimate": tail, "constraint_residual": float(abs(defect @ x))}
            for cf in CH:
                M = Ms[cf]
                r0 = float(np.linalg.norm(M @ x))
                A = M[:, P_idx] @ NP
                y, *_ = np.linalg.lstsq(A, -(M @ x), rcond=None)
                xp = np.zeros_like(x)
                xp[P_idx] = NP @ y
                xx = x + xp
                r1 = float(np.linalg.norm(M @ xx) / np.linalg.norm(xx))
                row[cf] = {"reading_no_correction": r0, "reading_with_P_correction": r1,
                           "over_eps": r1 / eps, "P_correction_norm": float(np.linalg.norm(xp)),
                           "P_correction_over_eps": float(np.linalg.norm(xp) / eps),
                           "constraint_residual_total": float(abs(defect @ xx)),
                           "channels": channel_norms(z, xx / np.linalg.norm(xx)) if cf == "D" else None}
            rec["seq"].append(row)
            print(json.dumps({"eps": eps, "K": K, "w": w, "D": row["D"]["over_eps"], "A": row["A"]["over_eps"],
                              "D_noP": row["D"]["reading_no_correction"] / eps}), flush=True)
        ws = [r["w"] for r in rec["seq"]]
        Dv = [r["D"]["reading_with_P_correction"] for r in rec["seq"]]
        rec["D_slope_in_w_last4"] = float(np.polyfit(np.log(ws[-4:]), np.log(Dv[-4:]), 1)[0])
        rec["D_slope_in_w_first4"] = float(np.polyfit(np.log(ws[:4]), np.log(Dv[:4]), 1)[0])
        res["files"].append(rec)
        json.dump(res, open(out, "w"), indent=1)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
