"""Route H2: configuration-D minimum gain across the certified delay interval and at its walls (numerically observed).

usage: python -B h2_gain_scan.py M2_DIR EPS LAM K n OUT_JSON d1,d2,...
Uses route M2's observation code unchanged (m2_tangent.M2Tangent, gains; m2_scan.background_diag): one integration
with outputs at every requested delay, route 1's s = 0 norms, admissible subspace = momentum constraint, |k| <= K,
n = 4K grid, DOP853 rtol 1e-12. Reported per delay: the three smallest admissible singular values of configurations
A and D, D/eps, and min_theta |U_theta(c)| with its location. Finite band only; not a certificate.
"""
import json
import math
import sys
import time

sys.path.insert(0, sys.argv[1])
from m2_tangent import M2Tangent, gains  # noqa: E402
from m2_scan import background_diag  # noqa: E402

A0 = 2.0


def main(eps, lam, K, n, out, delays):
    t0 = time.time()
    prob = M2Tangent(eps, lam * eps, K, n)
    rec = {"eps": eps, "lam": lam, "eta": lam * eps, "K": K, "n": n, "momentum_mean_a": prob.momentum_mean_a,
           "rows": []}
    ds = sorted(delays)
    for (c, y), d in zip(prob.integrate([A0 + d for d in ds]), ds):
        rows, tail = prob.observe(c, y)
        sA, _, _ = gains(prob, rows, "A")
        sD, _, _ = gains(prob, rows, "D")
        bg = background_diag(prob, c, y)
        r = {"d": d, "A": [float(v) for v in sA], "D": [float(v) for v in sD], "D_over_eps": float(sD[0] / eps),
             "min_abs_U_theta_c_over_eps": bg["min_abs_U_theta_c"] / eps, "argmin_theta": bg["argmin_theta"],
             "mean_lambda_theta_c": bg["mean_lambda_theta_c"]}
        rec["rows"].append(r)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k != "A"}), flush=True)
        json.dump(rec, open(out, "w"), indent=1)
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(float(a[2]), float(a[3]), int(a[4]), int(a[5]), a[6], [float(x) for x in a[7].split(",")])
