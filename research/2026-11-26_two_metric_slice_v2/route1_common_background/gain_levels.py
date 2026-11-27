"""Numerically observed smallest gain of the linearized two-metric map at Sobolev levels s = 0, 1, 3 (route 1 follow-up).

gain(f) = (||(dP, e^P dQ)(c)||_{H^{s+1}}^2 + ||dlambda_th(c)||_{H^s}^2)^{1/2} / ||f||_{H^s}, modes |k| <= M, complex step.
Compare 1/sigma_min with the certified C_s of explicit_constants.json (which uses the sum of the two reading norms,
so C_s >= 1/(sqrt2 sigma_min) is the consistency requirement).

Usage: python -B gain_levels.py eps M
"""
import json
import sys
import time
from fractions import Fraction

from nv_numeric import linearized_gain

if __name__ == "__main__":
    eps, M = float(Fraction(sys.argv[1])), int(sys.argv[2])
    t0 = time.time()
    rows = []
    for s in (0, 1, 3):
        g = linearized_gain(1, 2.0, 0.2, eps, 64, M, s=s)
        rows.append({"s": s, "sigma_min": g["sigma_min"], "sigma_min_over_eps": g["sigma_min_over_eps"],
                     "weakest": g["weakest_direction_top_components"][:2], "one_over_sigma_min": 1 / g["sigma_min"]})
        print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    print(json.dumps({"eps": eps, "modes": M, "rows": rows, "wall_seconds": time.time() - t0}, indent=1))
