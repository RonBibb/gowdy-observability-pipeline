"""Route QB (wave C): float gains of a few explicit transverse packets at the frozen point (numerically observed;
used only to choose an input for the rigorous bracket). M2's observation code unchanged.
w = sin(m th) sin^{2n}(th) or sin(m th) cos^{2n}(th) (odd, pi-periodic for even m: constraint exact, eps = 0 kernel).
usage: python -B b1_qb_packets_float.py M2_DIR J OUT_JSON
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
from m2_tangent import M2Tangent  # noqa: E402

t0 = time.time()
J, out = int(sys.argv[2]), sys.argv[3]
eps, lam = 1e-4, 0.03
prob = M2Tangent(eps, lam * eps, J, 4 * J)
(c, y), = list(prob.integrate([2.0 + math.pi / 2]))
rows, tail = prob.observe(c, y)
lab = prob.labels
nth = 4096
th = 2 * math.pi * np.arange(nth) / nth
packets = {"sin64": np.sin(64 * th), "sin64_sin8": np.sin(64 * th) * np.sin(th) ** 8,
           "sin64_sin32": np.sin(64 * th) * np.sin(th) ** 32, "sin64_cos8": np.sin(64 * th) * np.cos(th) ** 8,
           "sin32_sin16": np.sin(32 * th) * np.sin(th) ** 16, "sin48_sin32": np.sin(48 * th) * np.sin(th) ** 32,
           "sin16_sin32": np.sin(16 * th) * np.sin(th) ** 32, "sin2": np.sin(2 * th)}
kout = prob.kU.astype(float)
res = dict(eps=eps, lam=lam, d="pi/2", J=J, readings_tail=tail, packets={})
for name, wv in packets.items():
    coef = np.fft.fft(wv) / nth
    kk = np.fft.fftfreq(nth, 1.0 / nth).round().astype(int)
    x = np.zeros(prob.m, dtype=complex)
    lost = 0.0
    for ci, kv in zip(coef, kk):
        if abs(ci) < 1e-15:
            continue
        if abs(kv) > J:
            lost += abs(ci) ** 2
            continue
        x[lab.index(("Q", int(kv)))] = ci
    levels = []
    for s in range(4):
        wk = (1 + kout ** 2) ** (s / 2)
        V = np.sqrt(np.sum(np.abs(wk * (rows["OP"].T @ x)) ** 2) + np.sum(np.abs(wk * (rows["OQ"].T @ x)) ** 2))
        Rc = np.sqrt(np.sum(np.abs(wk * (rows["Rc"].T @ x)) ** 2))
        Ra = np.sqrt(np.sum(np.abs(wk * (rows["Ra"].T @ x)) ** 2))
        nf = math.sqrt(sum(abs(ci) ** 2 * (1 + kv ** 2) ** s for ci, kv in zip(coef, kk)))
        levels.append(dict(s=s, V=float(V / nf / eps), Rc=float(Rc / nf / eps), Ra=float(Ra / nf / eps),
                           gain_sum=float((V + Rc + Ra) / nf / eps), constant=float(nf / (V + Rc + Ra))))
    res["packets"][name] = dict(lost_mass=lost, levels=levels)
    print(name, [round(L["gain_sum"], 3) for L in levels], [round(L["Ra"], 3) for L in levels], flush=True)
res["wall_s"] = time.time() - t0
res["label"] = "numerically observed (float); used only to choose the bracket input"
json.dump(res, open(out, "w"), indent=1)
