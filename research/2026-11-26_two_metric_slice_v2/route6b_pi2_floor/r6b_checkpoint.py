"""Route 6B checkpoint files for the referee (6R) and the v3 worker T1.

usage: python -B r6b_checkpoint.py EXP_K512.npz an_K512_dirs.json an_K512_pi2.json [an_K1024_pi2.json]
writes: weakest_directions.json, symbol_block.json
"""
import json
import math
import sys

import numpy as np


def row_label(i, M):
    nm = 2 * M + 1
    if i < 3 * nm:
        return ["OP", "OQ", "Rc"][i // nm], int(i % nm - M)
    if i == 3 * nm:
        return "Lc", 0
    return "Ra", int(i - 3 * nm - 1 - M)


def main():
    exp, dirs, an = sys.argv[1:4]
    z = np.load(exp)
    R = [z["R0"], z["R1"], z["R2"]]
    K, M = int(z["K"]), int(z["M"])
    D = json.load(open(dirs))
    A = json.load(open(an))
    meta = {
        "route": "6B", "delay": "d = pi/2 (c = 2 + pi/2)",
        "background": "route 1: a = 2, P = 1/5 + eps cos th, Q = eps sin th, P_t = -1/4, Q_t = 0 at t = 2",
        "unknowns": "frame velocities f_P = dP_t(a), f_Q = e^{P(a)} dQ_t(a); initial position fixed",
        "normalization": "sum_k (|fP_k|^2 + |fQ_k|^2) = 1, i.e. (1/2pi) int (|f_P|^2 + |f_Q|^2) dth = 1; "
                         "f(th) = sum_k f_k e^{ik th}; real functions (f_{-k} = conj f_k)",
        "readings": "configuration D, route 3-4 wave-4 norms: OP_k = <k> dP(c)_k, OQ_k = <k> (e^{P(c)} dQ(c))_k, "
                    "Rc_k = dlambda_theta(c)_k, Ra_k = dlambda_theta(a)_k, Lc = dLambda(c); gain = smallest "
                    "singular value on the momentum-constraint subspace",
        "operator": "eps-expansion R0 + eps R1 + eps^2 R2 (route 6B r6b_expand.py), truncated to |k| <= K; matches "
                    "route 3-4's full tangent map to <= 3e-8 relative at eps <= 3e-4, K <= 128",
        "sectors": "E: P cos / Q sin (sigma-even); O: P sin / Q cos (sigma-odd, carries the momentum constraint); the two "
                   "bottoms are nearly degenerate",
        "label": "numerically observed: finite-band minima, not continuum bounds",
    }
    cases = list(D["directions"])
    if len(sys.argv) > 4:
        cases += json.load(open(sys.argv[4]))["directions"]
    out = {"meta": meta, "cases": cases, "p1_first_order": D.get("p1")}
    json.dump(out, open("weakest_directions.json", "w"))
    # symbol block: raw expansion entries of the columns needed for L1, L2 at k0 = 64 and 256
    blocks = []
    for k0 in (64, 256):
        cols = []
        for k in (k0, k0 + 2, k0 + 4):
            cols.append(("Q", k))
        for m in range(k0 - 1, k0 + 6, 2):
            cols += [("P", m), ("Q", m)]
        cols += [("P", 0), ("Q", 0)]
        entries = []
        for ch, k in cols:
            c = (0 if ch == "P" else 2 * K + 1) + k + K
            for j in range(3):
                nz = np.nonzero(np.abs(R[j][:, c]) > 0)[0]
                for i in nz:
                    name, m = row_label(int(i), M)
                    v = R[j][i, c]
                    entries.append({"order": j, "col": [ch, k], "row": [name, m], "re": float(v.real), "im": float(v.imag)})
        blocks.append({"k0": k0, "columns": [list(x) for x in cols], "entries": entries})
    sym = {"meta": meta, "recipe": (
        "For an even Q mode k (kernel at eps = 0): r1 = R1 e_k; odd-mode correction v = -sum_{m = k+-1, ch in {P,Q}} "
        "<R0 e_{ch,m}, r1>/|R0 e_{ch,m}|^2 e_{ch,m}; L1 = r1 + R0 v (equals the Ra rows of r1 exactly); "
        "L2 = R2 e_k + R1 v, minus its projections on R0 e_{P,0} and R0 e_{Q,0}; B_{k',k} = <L2_{k'}, L2_k>; "
        "T(th)^2 = B_kk + 2 Re(B_{k+2,k} e^{2i th}) + 2 Re(B_{k+4,k} e^{4i th}) (k -> infinity); c2 = T(pi/2) = "
        "sqrt(B_kk - 2 Re B_{k+2,k} + 2 Re B_{k+4,k})."),
        "symbol_vs_k": A["symbol"], "symbol_if_even_P_direction_free": A["symbol_PEproj"], "blocks": blocks,
        "c2_estimate": A["symbol"][-1]["T_pi2"]}
    json.dump(sym, open("symbol_block.json", "w"), indent=1)
    print("written", len(out["cases"]), "direction cases;", sum(len(b["entries"]) for b in blocks), "block entries")


if __name__ == "__main__":
    main()
