"""Route 1 background: exact predicted amplification A = ||R||_F of the least-squares estimator's same-draw linear
prediction, R = (A^T J_t)^{-1} A^T (J_t at the truth, 0.01 eps), per configuration, at several eps (no reconstructions).
Tests the two-term error law A(eps)^2 = a_w^2/eps^2 + a_r^2 fitted from eps = 1e-4 and 3e-4 on further amplitudes.

usage: python -B amp_route1.py OUT_JSON eps1 eps2 ...
"""
import json
import math
import sys
import time

import numpy as np

from noise_route1 import CONFIGS, Setting
from route1_bg import Route1BG


def main(out, epss):
    rec = {"K": 32, "n_obs": 1024, "n_sim": 1024, "rows": []}
    for eps in epss:
        t0 = time.time()
        st = Setting(Route1BG(eps), 32, 1024, 1024)
        row = {"eps": eps, "build_s": st.build_s}
        for cf in CONFIGS:
            row[cf] = {"A_truthjac": float(np.linalg.norm(st.R_ls[cf], "fro")),
                       "A_bgjac": float(np.linalg.norm(st.pinv[cf], "fro")),
                       "sv_min": float(st.sv[cf][-1]), "sv_3": [float(x) for x in st.sv[cf][-3:][::-1]]}
        rec["rows"].append(row)
        print(json.dumps({"eps": eps, **{cf: row[cf]["A_truthjac"] for cf in CONFIGS}, "t": time.time() - t0}),
              flush=True)
        json.dump(rec, open(out, "w"), indent=1)
    # two-term law from eps = 1e-4 and 3e-4, tested on the others
    by = {r["eps"]: r for r in rec["rows"]}
    if 1e-4 in by and 3e-4 in by:
        law = {}
        for cf in ("A", "C", "D"):
            A1, A3 = by[1e-4][cf]["A_truthjac"], by[3e-4][cf]["A_truthjac"]
            aw2 = (A1 ** 2 - A3 ** 2) / (1e8 - 1 / 9e-8)
            ar2 = A1 ** 2 - aw2 * 1e8
            law[cf] = {"a_w": math.sqrt(aw2) if aw2 > 0 else None, "a_r": math.sqrt(ar2) if ar2 > 0 else None,
                       "test": {str(e): {"measured": by[e][cf]["A_truthjac"],
                                         "law": math.sqrt(max(aw2 / e ** 2 + ar2, 0)),
                                         "rel_dev": by[e][cf]["A_truthjac"] / math.sqrt(max(aw2 / e ** 2 + ar2, 1e-300)) - 1}
                                for e in by if e not in (1e-4, 3e-4)}}
        rec["two_term_law"] = law
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], [float(x) for x in sys.argv[2:]])
