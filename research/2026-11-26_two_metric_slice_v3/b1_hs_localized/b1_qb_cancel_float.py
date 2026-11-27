"""Route QB (wave C): float check of the cancelled bracket directions f = (eps phi, w) (numerically observed; a check of
the first-order cancellation, not a bound). M2's code unchanged; phi from the certificate JSON (interval midpoints).
usage: python -B b1_qb_cancel_float.py M2_DIR J CERT_JSON [CERT_JSON ...] OUT_JSON
"""
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np

sys.path.insert(0, sys.argv[1])
from m2_tangent import M2Tangent  # noqa: E402

t0 = time.time()
J = int(sys.argv[2])
certs, out = sys.argv[3:-1], sys.argv[-1]
eps, lam = 1e-4, 0.03
prob = M2Tangent(eps, lam * eps, J, 4 * J)
(c, y), = list(prob.integrate([2.0 + math.pi / 2]))
rows, tail = prob.observe(c, y)
lab = prob.labels
kout = prob.kU.astype(float)
res = dict(eps=eps, lam=lam, d="pi/2", J=J, readings_tail=tail, directions={})
for cf in certs:
    C = json.load(open(cf))
    inp = C["input"]
    x = np.zeros(prob.m, dtype=complex)
    for m, b in inp["coefficients"].items():            # w = sum b_m sin(m th)
        bm = float(Fraction(b))
        x[lab.index(("Q", int(m)))] += bm / (2j)
        x[lab.index(("Q", -int(m)))] += -bm / (2j)
    for k, (lo, hi) in inp["phi_cos_coefficients"].items():   # f_P = eps phi, phi = sum phi_k cos(k th)
        ph = 0.5 * (lo + hi)
        x[lab.index(("P", int(k)))] += eps * ph / 2
        x[lab.index(("P", -int(k)))] += eps * ph / 2
    levels = []
    for s in range(4):
        wk = (1 + kout ** 2) ** (s / 2)
        V = np.sqrt(np.sum(np.abs(wk * (rows["OP"].T @ x)) ** 2) + np.sum(np.abs(wk * (rows["OQ"].T @ x)) ** 2))
        Rc = np.sqrt(np.sum(np.abs(wk * (rows["Rc"].T @ x)) ** 2))
        Ra = np.sqrt(np.sum(np.abs(wk * (rows["Ra"].T @ x)) ** 2))
        kin = np.array([k for _, k in lab], dtype=float)
        nf = math.sqrt(float(np.sum(np.abs(x) ** 2 * (1 + kin ** 2) ** s)))
        levels.append(dict(s=s, V=float(V / nf / eps), Rc=float(Rc / nf / eps), Ra=float(Ra / nf / eps),
                           gain_sum=float((V + Rc + Ra) / nf / eps), constant=float(nf / (V + Rc + Ra))))
    res["directions"][cf] = levels
    print(cf, [(round(L["V"], 4), round(L["Rc"], 4), round(L["Ra"], 4), round(L["gain_sum"], 4), round(L["constant"], 1)) for L in levels], flush=True)
res["wall_s"] = time.time() - t0
res["label"] = "numerically observed (float); checks the first-order cancellation of the certified directions"
json.dump(res, open(out, "w"), indent=1)
