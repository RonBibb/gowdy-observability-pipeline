"""Route S diagnostic: split the surrogate maximizer into its k <= 8 part and the rest; readings of each part from the
expansion (A3) and, for the low part, from the full linearization on a small grid."""
import json, math, sys
import numpy as np
import scipy.sparse as sp
V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets"); sys.path.insert(0, f"{V3}/s_halfturn_fixed_eps")
import t1_big_speed as B
import s_packets as SP
eps = float(sys.argv[1]); path = sys.argv[2]
z = np.load(path); colk, colc, y = z["colk"], z["colc"], z["y_max"]
A0, ck, cc, rowm, rowLc = B.assemble(2048, eps)
w3row = np.where(rowLc, 1.0, (1 + rowm ** 2) ** 1.5)
A3 = sp.diags(w3row) @ A0
win = (1 + colk.astype(float) ** 2) ** 1.5
lo = colk <= 8
for name, yy in (("all", y), ("low_k<=8", np.where(lo, y, 0)), ("high_k>8", np.where(lo, 0, y))):
    r = A3 @ yy
    print(json.dumps({"part": name, "L2": float(np.linalg.norm(yy)), "H3": float(np.linalg.norm(win * yy)),
                      "expansion_readings_s3": float(np.linalg.norm(r)),
                      "dv_F0": float(np.linalg.norm(B.f0_diag(colk, colc)["v"] * yy))}), flush=True)
ylo = np.where(lo, y, 0)
fP, fQ = SP.grids(colk, colc, ylo, 64)
rec = SP.analyze(fP, fQ, eps, "max_low_part")
print(json.dumps({k: rec[k] for k in ("readings_s3", "readings_s3_channels", "dv_H2_full", "ratio_v", "defect_F")}), flush=True)
top = np.argsort(-np.abs(win * y))[:8]
print(json.dumps({"largest_H3_components": [[int(colk[i]), str(colc[i]), float(y[i]), float(win[i] * y[i])] for i in top]}))
