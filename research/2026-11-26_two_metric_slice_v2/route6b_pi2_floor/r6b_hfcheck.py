"""Route 6B: is the expansion remainder uniform in frequency? Compare R0 + eps R1 + eps^2 R2 (from an assembled K file) with
route 3-4's full tangent map in high-frequency windows (r1_tangent.py carrier kappa, inputs kappa + j, |j| <= J).

usage: python -B r6b_hfcheck.py EXP.npz OUT.json J n kappa1 kappa2 ... -- eps1 eps2 ...
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, "../route34_measurements_noise")
from r1_tangent import R1Tangent          # noqa: E402


def main():
    a = sys.argv
    path, out, J, n = a[1], a[2], int(a[3]), int(a[4])
    sep = a.index("--")
    kappas = [int(x) for x in a[5:sep]]
    epss = [float(x) for x in a[sep + 1:]]
    z = np.load(path)
    R = [z["R0"], z["R1"], z["R2"]]
    K, M, d = int(z["K"]), int(z["M"]), float(z["d"])
    nm = 2 * M + 1
    c = 2.0 + d
    rec = {"input": path, "J": J, "n": n, "d": d, "cases": []}
    for kappa in kappas:
        for eps in epss:
            t0 = time.time()
            prob = R1Tangent(eps, kappa, J, n)
            (cc, y), = list(prob.integrate([c]))
            rows, tail = prob.observe(cc, y)
            Re = R[0] + eps * R[1] + eps ** 2 * R[2]
            worst = {"OP": 0.0, "OQ": 0.0, "Rc": 0.0, "Ra": 0.0}
            scale = {"OP": 0.0, "OQ": 0.0, "Rc": 0.0, "Ra": 0.0}
            for i, (ch, k) in enumerate(prob.labels):
                col = (0 if ch == "P" else 2 * K + 1) + k + K
                for name, base in (("OP", 0), ("OQ", nm), ("Rc", 2 * nm), ("Ra", 3 * nm + 1)):
                    full = rows[name][i] if name != "Ra" else rows["Ra"][i]
                    for idx, kb in enumerate(prob.kb):
                        m = kappa + kb
                        if abs(m) > M:
                            continue
                        diff = abs(full[idx] - Re[base + m + M, col])
                        worst[name] = max(worst[name], float(diff))
                        scale[name] = max(scale[name], float(abs(full[idx])))
            r = {"kappa": kappa, "eps": eps, "max_abs_remainder": worst, "max_abs_entry": scale, "tail": tail,
                 "max_remainder_over_eps3": max(worst.values()) / eps ** 3, "wall_s": round(time.time() - t0, 1)}
            rec["cases"].append(r)
            print(json.dumps(r), flush=True)
            json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
