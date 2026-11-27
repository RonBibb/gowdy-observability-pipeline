"""Solver tolerance check: nfev and accuracy of the nonlinear forward map vs (rtol, atol, N)."""
import json, sys, time
import numpy as np
from gowdy_core import CircularLoop, evolve, theta_grid
from pipeline import make_truth, Forward

bg = CircularLoop()
out = []
for d in [float(x) for x in sys.argv[2:]]:
    c = bg.a + d
    ref = None
    for n, rtol, atol in ((4096, 1e-13, 1e-14), (4096, 1e-12, 1e-13), (4096, 1e-12, 1e-12), (4096, 1e-11, 1e-13),
                          (8192, 1e-12, 1e-13), (2048, 1e-12, 1e-13)):
        fwd = Forward(bg, c, n, 1024, rtol=rtol, atol=atol)
        truth = make_truth(n, 32, 1.0, 1e-2, 2026)
        t0 = time.time(); n0 = fwd.nfev
        data = fwd(truth)
        rec = {"delay": d, "n_sim": n, "rtol": rtol, "atol": atol, "nfev": fwd.nfev - n0, "wall_s": time.time() - t0}
        vec = np.concatenate([data["P"], data["Q"], data["lam_c"]])
        if ref is None:
            ref = vec
        rec["max_diff_vs_first"] = float(np.max(np.abs(vec - ref)))
        out.append(rec)
        print(rec, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
