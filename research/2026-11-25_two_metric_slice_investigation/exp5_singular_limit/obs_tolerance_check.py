"""Discriminating test for the E1 observation-norm discrepancy.

Runs the paper's own areal-time evolve (check_nonlinear_sampling.evolve, imported read-only from $CI with -B)
on the driver's initial data at the committed tolerance and at tighter ones, and compares the two-later-snapshot
H^4 differences with the committed JSON and with this experiment's longdouble evaluator.
Usage: python -B obs_tolerance_check.py <CI dir> <validate_driver_ld96.json>
"""
import json
import math
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import check_low_velocity_tail as tail          # noqa: E402  (paper's driver, read-only)
from check_nonlinear_sampling import evolve     # noqa: E402

committed = json.load(open(sys.argv[1] + "/low_velocity_checks.json"))
mine = json.load(open(sys.argv[2]))
n, amplitude, delays = 192, 0.00025, [0.02, math.pi/12]
out = {"tolerances": {}}
for tol in (8e-14, 3e-14, 2.3e-14):
    def measured(data, tol=tol):
        # same call as the driver with the tolerance under test (evolve sets atol = 0.025 tol)
        return evolve(data, tail.AREAL_START, delays, "fourier", tol)[:, [0, 2]]
    ref = measured(tail.initial_fields(n, amplitude))
    rows = []
    for c in (3e-5, 1.5e-5, 7.5e-6):
        rows.append(tail.norms(measured(tail.initial_fields(n, amplitude, c)) - ref, 4))
    out["tolerances"][f"rtol={tol:g}"] = rows
committed_rows = [r["two_later_snapshot_H4_difference"] for r in committed["perturbation_comparisons"]]
mine_rows = [r["observation_H4_mine"] for r in mine["perturbations"]]
out["committed"] = committed_rows
out["mine_longdouble_n96"] = mine_rows
out["driver_minus_mine"] = {k: [d - m for d, m in zip(v, mine_rows)] for k, v in out["tolerances"].items()}
out["committed_minus_mine"] = [c - m for c, m in zip(committed_rows, mine_rows)]
print(json.dumps(out, indent=1))
