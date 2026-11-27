#!/usr/bin/env python3
"""Route B6: output-mode decomposition of the eps = 0 readings of the critical longitudinal column at a bad delay.

usage: python -B b6_column_modes.py MAPS_e0.npz OUT.json
For the column P cos(k th) at the delay names z2_p0000 (k = 2), z4_p0000, z4a_p0000 (k = 4), z6_p0000 (k = 6), and for
comparison at pi2, reports the output coefficient at mode k of dP(c) and dlambda_th(c) (rfft/n), the H^4/H^3-weighted
reading carried by output mode k alone and by all other output modes, and where the off-mode part sits.
"""
import json
import math
import sys

import numpy as np

z = np.load(sys.argv[1], allow_pickle=False)
labs = [str(x) for x in z["E_labels"]]
out = {}
for name, k in (("z2_p0000", 2), ("pi2", 2), ("z4_p0000", 4), ("z4a_p0000", 4), ("z6_p0000", 6)):
    i = labs.index(f"Pcos{k}")
    w_in = (1 + k * k) ** 1.5 / math.sqrt(2)
    OP, Rc = z[f"E_{name}_OP"][i], z[f"E_{name}_Rc"][i]
    L = OP.shape[0]
    kk = np.arange(L)
    w4 = (1 + kk ** 2.0) ** 2
    w3 = (1 + kk ** 2.0) ** 1.5
    e = 2 * (np.abs(OP) ** 2 * w4 ** 2 + np.abs(Rc) ** 2 * w3 ** 2)
    e[0] /= 2
    e = e[:L - 1]
    on = float(math.sqrt(e[k]) / w_in)
    off = float(math.sqrt(e.sum() - e[k]) / w_in)
    top = np.argsort(-e)[:5]
    out[name] = {"k": k, "OP_mode_k": [float(OP[k].real), float(OP[k].imag)], "Rc_mode_k": [float(Rc[k].real), float(Rc[k].imag)],
                 "reading_mode_k_per_unit_H3": on, "reading_other_modes_per_unit_H3": off,
                 "largest_output_modes": [int(t) for t in top], "max_abs_OP_coef_off_mode": float(np.max(np.abs(np.delete(OP[:L-1], k))))}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=1))
