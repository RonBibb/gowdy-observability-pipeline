"""Route S, wave D: timing probe of the validated low fields at larger k (no result; diagnostics only)."""
import json
import sys
import time

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
import s_lowfields as LF  # noqa: E402

K_ = HB.constants()
P1 = LF.RC.P1(LF.CH)
for k in [int(x) for x in sys.argv[1:]]:
    t0 = time.time()
    sols = {}
    for n in (k - 1, k + 1):
        sols[(n, 1, 0)], sols[(n, 0, 1)] = LF.Sol(n, 1, 0), LF.Sol(n, 0, 1)
    sols[(k, 0, 1)] = LF.Sol(k, 0, 1)
    t1 = time.time()
    r = LF.fields(k, k + 1, P1, sols, K_)
    print(json.dumps({"k": k, "sol_s": t1 - t0, "fields_s": time.time() - t1}), flush=True)
