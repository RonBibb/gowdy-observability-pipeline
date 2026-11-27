"""Route QB (wave C): float diagnostic of the bracket direction (numerically observed; not a bound).

Readings of f = (0, sin(k0 th)) at the frozen point with route M2's observation code unchanged (M2Tangent, DOP853,
rtol 1e-12), in the norms of RESULTS section 2: ||V(c)||_{H^{s+1}}, ||dlambda_th(c)||_{H^s}, ||dlambda_th(a)||_{H^s}.
usage: python -B b1_qb_direction_float.py M2_DIR K0 J OUT_JSON
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
from m2_tangent import M2Tangent  # noqa: E402

t0 = time.time()
k0, J, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
eps, lam = 1e-4, 0.03
prob = M2Tangent(eps, lam * eps, J, 4 * J)
(c, y), = list(prob.integrate([2.0 + math.pi / 2]))
rows, tail = prob.observe(c, y)
lab = prob.labels
x = np.zeros(prob.m, dtype=complex)
x[lab.index(("Q", k0))] = 1 / (2j)
x[lab.index(("Q", -k0))] = -1 / (2j)
kout = prob.kU.astype(float)
rec = dict(eps=eps, lam=lam, d="pi/2", k0=k0, J=J, n=4 * J, readings_tail=tail, levels=[])
for s in range(4):
    wk = (1 + kout ** 2) ** (s / 2)
    V = np.sqrt(np.sum(np.abs(wk * (rows["OP"].T @ x)) ** 2) + np.sum(np.abs(wk * (rows["OQ"].T @ x)) ** 2))
    Rc = np.sqrt(np.sum(np.abs(wk * (rows["Rc"].T @ x)) ** 2))
    Ra = np.sqrt(np.sum(np.abs(wk * (rows["Ra"].T @ x)) ** 2))
    nf = (1 + k0 ** 2) ** (s / 2) / math.sqrt(2)
    rec["levels"].append(dict(s=s, V_c=float(V / nf / eps), dlambda_c=float(Rc / nf / eps), dlambda_a=float(Ra / nf / eps),
                              gain_sum_over_eps=float((V + Rc + Ra) / nf / eps),
                              gain_rss_over_eps=float(math.sqrt(V ** 2 + Rc ** 2 + Ra ** 2) / nf / eps),
                              constant_of_this_direction=float(nf / (V + Rc + Ra))))
rec["wall_s"] = time.time() - t0
rec["label"] = "numerically observed (float evolution of one explicit input; a diagnostic, not a bound)"
json.dump(rec, open(out, "w"), indent=1)
print(json.dumps(rec["levels"]))
