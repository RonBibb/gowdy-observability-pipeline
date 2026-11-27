"""Route B1: two small numerical checks (numerically observed).

dn   : sup |d^j dn| of the evolved true unit normal (remainder equations, b1_remainder_bg) minus the leading one, spectral derivatives after
       a cut at |k| <= 200, compared with the certified jets (b1_dn_jets.py).
qturn: T-level finite-section bounds at the quarter turn (lam = 0, d = pi/4, configuration A: output q Z(a) only),
       the control family of route 1, s = 0..3, K = 64, 128, 256.
usage: python -B b1_misc.py dn EPS LAM d OUT | qturn EPS OUT
"""
import json
import math
import sys

import numpy as np

import b1_tlevel as TL
import b1_tlevel_sweep as SW


def dn_check(eps, lam, d, out, n=8192, kcut=200):
    th = 2 * math.pi * np.arange(n) / n
    import b1_remainder_bg as RB
    hook = RB.hook_factory({})
    V1, V2 = hook(eps, lam, d, th)
    W1, W2 = TL.leading_tangent(eps, lam, d, th)
    def normal(a, b):
        r = np.hypot(a, b)
        return -b / r, a / r
    n1, n2 = normal(V1, V2)
    m1, m2 = normal(W1, W2)
    k = np.fft.fftfreq(n, 1.0 / n)
    res = {}
    for name, (x, y) in dict(dn=(n1 - m1, n2 - m2), n_true=(n1, n2), n_lead=(m1, m2)).items():
        X, Y = np.fft.fft(x), np.fft.fft(y)
        X[np.abs(k) > kcut] = 0
        Y[np.abs(k) > kcut] = 0
        sups = []
        for j in range(4):
            dx = np.real(np.fft.ifft((1j * k) ** j * X))
            dy = np.real(np.fft.ifft((1j * k) ** j * Y))
            sups.append(float(np.max(np.hypot(dx, dy))))
        res[name] = sups
    rec = dict(eps=eps, lam=lam, d=d, n=n, kcut=kcut, sup_derivatives=res)
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps(rec))


def qturn(eps, out, flat=False):
    TL.CONFIG_A = True
    TL.FLAT_REF = flat
    TL.QUOTIENT = False
    recs = []
    for K in (64, 128, 256):
        B = TL.build(eps, 0.0, math.pi / 4, K)
        r = dict(eps=eps, lam=0.0, d=math.pi / 4, K=K, config="A", meta=B["meta"], levels=TL.levels(B))
        recs.append(r)
        print(json.dumps(dict(K=K, kg=[L["kg"] for L in r["levels"]], kn=[L["kn"] for L in r["levels"]],
                              peaks=[L["kg_peak"] for L in r["levels"]])), flush=True)
    json.dump(recs, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "dn":
        dn_check(float(a[2]), float(a[3]), {"pi/2": math.pi / 2}.get(a[4]) or float(a[4]), a[5])
    else:
        qturn(float(a[2]), a[3], flat=len(a) > 4 and a[4] == "flat")
