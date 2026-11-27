"""Route N4 cross-check of B6's configuration-A speed constant at pi/2: all grid rows against rows <= K + 4."""
import json
import sys

import numpy as np

import n4_analyze as N

out = {}
for e in ("1e-5", "3e-5", "1e-4"):
    p = f"/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/b6/maps_e{e}_K64.npz"
    m = N.Maps(p)
    row = {"file": p, "sha256": N.sha(p)}
    for tag, margin in (("rows_le_K+4", 4), ("all_rows", 10 ** 6)):
        m.KR = m.K + margin
        m._A = {}
        tA = N.E2(m, "pi2", "A")
        tD = N.E2(m, "pi2", "D")
        row[tag] = {"C_v_A": tA.info["C_v"], "s_min_A": tA.info["s_min"], "C_v_D": tD.info["C_v"]}
    row["C_v_A_times_eps_restricted"] = row["rows_le_K+4"]["C_v_A"] * float(e)
    out[e] = row
    print(json.dumps({e: row}), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
