"""Route M2: the low admissible spectrum of configuration D at d = pi/2 (which family is weakest, and how each moves).

usage: python -B m2_spectrum.py EPS K n OUT_JSON R1,R2,...   (R = eta/eps)
For each eta: the 16 smallest admissible singular values of D at c = 2 + pi/2 (same rows and norms as m2_scan.py),
each with its right singular vector's mass on (P, Q) x (even, odd k), mass above |k| > K/2, and angular mass near
th = +-pi/2, near pi/4 + k pi/2 and near 0, pi. Used to follow the transverse (Q, even k) family and the longitudinal
(P, even k) family separately through the crossover. Checkpoints OUT_JSON after every eta.
"""
import json
import math
import os
import sys
import time

import numpy as np

from m2_scan import A0, direction_summary
from m2_tangent import M2Tangent


def main(eps, K, n, out, ratios, count=16):
    t0 = time.time()
    rec = {"eps": eps, "K": K, "n": n, "d": math.pi / 2, "runs": []}
    for R in ratios:
        t1 = time.time()
        prob = M2Tangent(eps, R * eps, K, n)
        (c, y), = list(prob.integrate([A0 + math.pi / 2]))
        rows, tail = prob.observe(c, y)
        A = prob.matrix(rows, "D")
        N = prob.null_basis()
        _, s, Vh = np.linalg.svd(A @ N, full_matrices=False)
        modes = []
        for j in range(1, count + 1):
            x = N @ Vh[-j].conj()
            sm = direction_summary(prob, x, A, rows)
            for key in ("vector_re", "vector_im", "angular_mass_32_bins"):
                sm.pop(key)
            sm["sigma"] = float(s[-j])
            sm["sigma_over_eps"] = float(s[-j] / eps)
            modes.append(sm)
        rec["runs"].append({"eta_over_eps": R, "modes": modes, "tail": tail, "wall_s": time.time() - t1})
        json.dump(rec, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)
        q = [(round(m["sigma_over_eps"], 4), round(m["fractions"]["Q_even"], 2)) for m in modes[:8]]
        print(json.dumps({"R": R, "low8": q, "wall_s": time.time() - t1}), flush=True)
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(float(a[1]), int(a[2]), int(a[3]), a[4], [float(r) for r in a[5].split(",")])
