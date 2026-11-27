"""Entry-wise comparison of two column sets (same bands, chunks and grids), e.g. rtol 1e-10 vs 1e-12.

Usage: python -B compare_tolerances.py <tagA> <tagB> > out.json
"""
import glob
import json
import os
import platform
import sys

import numpy as np

SCRATCH = "/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous"

if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    rows = []
    worst = 0.0
    for fa in sorted(glob.glob(os.path.join(SCRATCH, a, "class*_band*_chunk*.npz"))):
        fb = os.path.join(SCRATCH, b, os.path.basename(fa))
        if not os.path.exists(fb):
            continue
        za, zb = np.load(fa), np.load(fb)
        assert list(za["k_out"]) == list(zb["k_out"]) and list(za["k_in"]) == list(zb["k_in"])
        diffs = {ch: float(np.max(np.abs(za[f"s0_{ch}"] - zb[f"s0_{ch}"]))) for ch in ("OP", "OQ", "Rc", "Ra", "Lam")}
        scale = float(max(np.max(np.abs(za[f"s0_{ch}"])) for ch in ("OP", "OQ", "Rc")))
        worst = max(worst, max(diffs.values()))
        rows.append({"file": os.path.basename(fa), "kmax_in": int(np.max(np.abs(za["k_in"]))),
                     "max_abs_difference": diffs, "max_abs_entry": scale})
    print(json.dumps({"platform": platform.platform(), "A": a, "B": b, "files": rows,
                      "max_abs_difference_all": worst}, indent=1))
