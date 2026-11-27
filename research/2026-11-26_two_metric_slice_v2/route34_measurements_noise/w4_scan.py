"""Wave 4: D (both full metrics) and A gains near d = pi/2 on route 1's background, with saved observation rows.

usage: python -B w4_scan.py MODE EPS K n OUT_JSON [SAVE_NPZ]
  MODE local : d = pi/2 + delta, delta in {0, +-1e-7, +-3e-7, +-1e-6, +-3e-6, +-1e-5, +-3e-5, +-1e-4, +-3e-4, +-1e-3,
               +-1e-2}; saves the rows at delta = 0 (for the explicit-sequence analysis) when SAVE_NPZ is given.
  MODE floor : d = pi/2 + delta, delta in [-0.02, 0.02] step 2.5e-4 (larger eps; locates the minimum over d).
  MODE zero  : delta in {-2.5e-4, 0, 2.5e-4} (env W4_METHOD=GBS: delta = 0 only, H = (pi/2)/W4_GBS_STEPS).
  MODE fine  : d = d0 + delta, delta in [-5e-4, 5e-4] step 2.5e-5 around d0 = pi/2 + float(env W4_D0) (default 0).
Gains on the admissible subspace (momentum constraint), route 1's norms (s = 0), DOP853 rtol 1e-12, t_eval at the
output only (no step storage).
"""
import json
import math
import os
import sys
import time

import numpy as np

from r1_tangent import R1Tangent, gains

A0 = 2.0


def deltas(mode):
    if mode == "local":
        base = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2]
        return sorted([-x for x in base] + [0.0] + base)
    if mode == "floor":
        return [round(-0.02 + 2.5e-4 * i, 10) for i in range(161)]
    if mode == "fine":
        return [round(-5e-4 + 2.5e-5 * i, 10) for i in range(41)]
    if mode == "zero":
        return [-2.5e-4, 0.0, 2.5e-4]
    raise SystemExit(mode)


def main(mode, eps, K, n, out, save=None):
    t0 = time.time()
    d0 = math.pi / 2 + float(os.environ.get("W4_D0", "0"))
    dl = deltas(mode)
    ds = [d0 + x for x in dl]
    prob = R1Tangent(eps, 0, K, n)
    rec = {"mode": mode, "eps": eps, "K": K, "n": n, "d0": d0, "rows": []}
    method = os.environ.get("W4_METHOD", "DOP853")
    H = None
    if method == "GBS":                       # outputs must be multiples of H from a: use delta = 0 only
        H = (math.pi / 2) / int(os.environ.get("W4_GBS_STEPS", "400"))
        ds, dl = [math.pi / 2], [0.0]
    rec["method"] = method
    rec["H"] = H
    for (c, y), d, dlt in zip(prob.integrate([A0 + x for x in ds], method=method, H=H), ds, dl):
        rows, tail = prob.observe(c, y)
        r = {"d": d, "delta": dlt, "tail": tail}
        for cf in ("A", "D"):
            s, _ = gains(prob, rows, cf, True, want_vector=False)
            r[cf] = [float(x) for x in s]
        rec["rows"].append(r)
        if save and dlt == 0.0:
            np.savez(save, OP=rows["OP"], OQ=rows["OQ"], Rc=rows["Rc"], Ra=rows["Ra"], Lc=rows["Lc"],
                     defect=prob.defect, labels=np.array([f"{c_}{k}" for c_, k in prob.labels]), kU=prob.kU,
                     eps=eps, K=K, n=n, d=d)
        json.dump(rec, open(out, "w"), indent=1)
    best = min(rec["rows"], key=lambda r: r["D"][0])
    rec["min_D"] = {"gain": best["D"][0], "over_eps": best["D"][0] / eps, "over_eps2": best["D"][0] / eps ** 2,
                    "at_delta": best["delta"]}
    rec["nfev"] = prob.nfev
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps({"mode": mode, "eps": eps, "K": K, "min_D": rec["min_D"], "wall_s": rec["wall_s"]}), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], float(a[2]), int(a[3]), int(a[4]), a[5], a[6] if len(a) > 6 else None)
