"""Route 6B: split T(pi/2)^2 = sum over reading channels of the second-order effective readings L2 (and the first-order
corrections' sizes), at a few high k, from an assembled expansion file.

usage: python -B r6b_channels.py EXP.npz OUT.json k1 k2 ...
"""
import json
import sys

import numpy as np


def main():
    z = np.load(sys.argv[1])
    R0, R1, R2 = z["R0"], z["R1"], z["R2"]
    K, M = int(z["K"]), int(z["M"])
    nm = 2 * M + 1
    chans = {"OP": slice(0, nm), "OQ": slice(nm, 2 * nm), "Rc": slice(2 * nm, 3 * nm), "Lc": slice(3 * nm, 3 * nm + 1),
             "Ra": slice(3 * nm + 1, 4 * nm + 1)}
    colQ = lambda k: (2 * K + 1) + k + K
    colP = lambda k: k + K
    n0 = np.einsum("ij,ij->j", R0.conj(), R0).real

    def L2(k):
        r1 = R1[:, colQ(k)]
        v = np.zeros(R0.shape[1], dtype=complex)
        for mm in (k - 1, k + 1):
            for cc in (colP(mm), colQ(mm)):
                v[cc] = -np.vdot(R0[:, cc], r1) / n0[cc]
        L = R2[:, colQ(k)] + R1 @ v
        for cc in (colP(0), colQ(0)):
            L = L - np.vdot(R0[:, cc], L) / n0[cc] * R0[:, cc]
        vP = [complex(v[colP(mm)]) for mm in (k - 1, k + 1)]
        vQ = [complex(v[colQ(mm)]) for mm in (k - 1, k + 1)]
        return L, vP, vQ

    out = {"input": sys.argv[1], "cases": []}
    for k in [int(x) for x in sys.argv[3:]]:
        Ls = {n: L2(k + n) for n in (0, 2, 4)}
        rec = {"k": k, "channels": {}, "odd_corrections_at_k": {"vP(k-1,k+1)": [[x.real, x.imag] for x in Ls[0][1]],
                                                                 "vQ(k-1,k+1)": [[x.real, x.imag] for x in Ls[0][2]]}}
        tot = 0.0
        for name, sl in chans.items():
            b = [np.vdot(Ls[n][0][sl], Ls[0][0][sl]) for n in (0, 2, 4)]
            t2 = b[0].real - 2 * b[1].real + 2 * b[2].real
            tot += t2
            rec["channels"][name] = {"b0": b[0].real, "b2": [b[1].real, b[1].imag], "b4": [b[2].real, b[2].imag],
                                     "T2_pi2_part": t2}
        rec["T2_pi2_total"] = tot
        rec["T_pi2"] = float(np.sqrt(tot))
        out["cases"].append(rec)
        print(json.dumps({"k": k, "T_pi2": rec["T_pi2"], "parts": {c: round(v["T2_pi2_part"], 6) for c, v in rec["channels"].items()},
                          "vP": rec["odd_corrections_at_k"]["vP(k-1,k+1)"], "vQ": rec["odd_corrections_at_k"]["vQ(k-1,k+1)"]}),
              flush=True)
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
