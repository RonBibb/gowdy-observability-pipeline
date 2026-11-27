"""Case (d) check: do the two exact Ernst branches (+g and -g) have coincident induced metrics at c = a + d?
At the node a they share P, Q and lambda (rank_two.tex). At c the transformed P differs by
log F_-(w) - log F_+(w), with F_+-(w) = cosh(s w) +- (g/s) sinh(s w). Float64, numerically observed.
Usage: python -B pair_check.py > pair_check.json
"""
import json
import math

import numpy as np

from kernel_numerics import A_, EPS, G_, K0, Q_, SIG, seed

rows = []
th = 2 * math.pi * np.arange(4096) / 4096
for d in (0.001, 0.004, 0.008, 0.0098837, 0.0646178464212837, 0.18904719148586374):
    u, up = seed(A_ + d)
    w = EPS * u * np.cos(K0 * th)
    Fp = np.cosh(SIG * w) + G_ / SIG * np.sinh(SIG * w)
    Fm = np.cosh(SIG * w) - G_ / SIG * np.sinh(SIG * w)
    rows.append(dict(d=d, sup_abs_P_plus_minus_P_minus=float(np.max(np.abs(np.log(Fm) - np.log(Fp)))),
                     leading_order_2_g_eps_u=2 * G_ * EPS * abs(u)))
print(json.dumps(dict(note="P differs between the branches at c unless u(c) = 0 (a node of the seed)", rows=rows), indent=1))
