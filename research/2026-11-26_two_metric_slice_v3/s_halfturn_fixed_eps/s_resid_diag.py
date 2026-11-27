"""Route S diagnostic: where does (I - R0 R0+) R1pq act on even-Q inputs? Rows with the largest residual."""
import json, sys
import numpy as np
V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets")
import t1_big_speed as B
K = int(sys.argv[1])
Ap, colk, colc, rowm, rowLc = B.assemble(K, 1.0)
Am = B.assemble(K, -1.0)[0]
Az = B.assemble(K, 0.0)[0]
A0, A1 = Az.toarray(), ((Ap - Am) / 2).toarray()
M = K + 2; blk = 2 * M + 1; nrow = A0.shape[0]
chan = np.full(nrow, "Lc", dtype=object); kind = np.full(nrow, "", dtype=object)
for co, name in enumerate(("OP", "OQ", "Rc", "Ra")):
    chan[co * blk:(co + 1) * blk] = name
    kind[co * blk:co * blk + M + 1] = "cos"; kind[co * blk + M + 1:(co + 1) * blk] = "sin"
rod = rowm.astype(int) % 2 == 1
rsel = rod & np.isin(chan, ["OP", "Rc", "OQ"])
cod = colk % 2 == 1; cev = ~cod
R0 = A0[np.ix_(rsel, cod)]; nrm2 = np.sum(R0 ** 2, axis=0)
P = (R0 / nrm2) @ R0.T
evQ = cev & (colc == "Q")
R1q = A1[np.ix_(rsel, evQ)]
res = R1q - P @ R1q
rows = np.nonzero(rsel)[0]
e = np.sum(res ** 2, axis=1)
top = np.argsort(-e)[:12]
out = [[str(chan[rows[i]]), str(kind[rows[i]]), int(rowm[rows[i]]), float(e[i]), float(np.sum(R1q[i] ** 2))] for i in top]
# which R0 columns touch these rows
print(json.dumps({"K": K, "resid_norm": float(np.linalg.norm(res, 2)), "top_rows(chan,kind,m,resid^2,R1^2)": out}))
cnt = {}
for i in range(len(rows)):
    key = f"{chan[rows[i]]}-{kind[rows[i]]}"
    cnt.setdefault(key, [0.0, 0.0])
    cnt[key][0] += float(e[i]); cnt[key][1] += float(np.sum(A0[rows[i]][cod] ** 2) > 0)
print(json.dumps({"resid^2 by channel-kind, and number of rows touched by an odd R0 column": cnt}))
