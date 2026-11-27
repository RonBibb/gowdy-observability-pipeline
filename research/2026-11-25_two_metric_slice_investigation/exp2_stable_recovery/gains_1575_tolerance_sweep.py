"""Float64 coordinate solver on mode 1575 at tighter tolerances: does the 7e-8 offset from mpmath shrink?"""
import json

import coord_spectral as cs

REF_ORBIT, REF_FULL = 4.228672508597779883906545e-05, 0.1179494011266188824567941  # gains_1575.json, dps 40, 64x14
rows = []
for N, rtol, bg in ((4096, 1e-13, 1e-14), (4096, 3e-14, 1e-14), (4096, 1e-12, 1e-14)):
    out = cs.observe_mode(1.6, 0.02, 1575, 4, 0.32, N=N, rtol=rtol, bg_rtol=bg)
    so = cs.singular_values(out["matrix"][:2])
    sf = cs.singular_values(out["matrix"])
    rows.append({"N": N, "rtol": rtol, "bg_rtol": bg, "orbit_min": so[1], "full_min": sf[1],
                 "orbit_rel_vs_mp": (so[1] - REF_ORBIT) / REF_ORBIT, "full_rel_vs_mp": (sf[1] - REF_FULL) / REF_FULL,
                 "leak": out["leakage_relative"], "nfev": out["nfev"]})
    print(rows[-1], flush=True)
json.dump({"note": "scipy clamps rtol below 2.22e-14", "rows": rows}, open("gains_1575_tolerance_sweep.json", "w"), indent=2)
