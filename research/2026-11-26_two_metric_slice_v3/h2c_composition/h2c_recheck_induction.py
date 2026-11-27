"""Route H2C: independent float re-evaluation of the method-(b) recursion (bookkeeping check, not a certificate).

Re-implements DERIVATION_H2C.md section 3 from scratch in plain floats, with the reading types kept as separate
columns (V, Lc, La), from the certified scalar bounds stored in out/halfturn_e*.json. It must reproduce the stored C_s to
about 1e-12 relative; a larger difference means a bookkeeping error in one of the two codes.

usage: python -B h2c_recheck_induction.py out/halfturn_e1e-4.json
"""
import json
import math
import sys
from math import comb as C

import numpy as np


def main(path):
    R = json.load(open(path))
    eps = eval(R["eps_max"])
    lam = eval(R["lam"])
    d1, d2 = (eval(x) for x in R["cell"])
    a = 2.0
    c1, c2 = a + d1, a + d2
    G, kap = R["G0_upper"], R["kappa_lower"]
    N = [1.0] + R["terminal"]["N_nu_c_upper"]
    mu = [x / eps for x in R["terminal"]["mu_tilde_upper"]]
    Na = [1.0] + R["initial"]["N_nu_a_upper"]
    mua = [x / eps for x in R["initial"]["mu_tilde_upper"]]
    U, Ot, Oh, K = R["U"], R["Om_t"], R["Om_th"], R["K"]
    qmax = max(1.0, 1.0 / d1)
    e_V, e_Lc, e_La = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    # ||d^i phi||, phi = dlth(c)/(2c) + <U_t, dV> + om_th <U_t, J V>
    phi = []
    for i in range(4):
        cV = sum(C(i, r) * (U[r] + sum(C(r, q) * Oh[q] * U[r - q] for q in range(r + 1))) for r in range(i + 1))
        phi.append(cV * e_V + e_Lc / (2 * c1))
    b = [sum(C(k, i) * mu[k - i] * phi[i] for i in range(k + 1)) for k in range(4)]
    g, F, Eh, Cs = [], [], [], []
    for s in range(4):
        if s == 0:
            Ec = (qmax + 1 / (2 * c1) + Ot[0]) * e_V + b[0]
        else:
            yr = sum(C(s, j) * N[j] * g[s - j] for j in range(1, s + 1))
            yr = yr + sum(C(s, j) * N[j] * b[s - j] for j in range(0, s + 1))
            yr = yr + (1 / (2 * c1) + sum(C(s, j) * Ot[j] for j in range(s + 1))) * e_V
            Ec = qmax * e_V + yr
        Fo = sum((d2 * C(s, j) * K[j] * Eh[s - j] for j in range(1, s + 1)), np.zeros(3))
        Rs = G * (Ec + Fo)
        I = sum(C(s, j) * mua[j] for j in range(s + 1)) / (2 * a) * e_La
        I = I + sum((C(s, j) * Na[j] * F[s - j] for j in range(1, s + 1)), np.zeros(3))
        I = math.sqrt(a / c1) * I
        gs = (Rs + I) / kap
        Fs = math.sqrt(c2 / a) * (G * gs + Rs)
        g.append(gs)
        F.append(Fs)
        Eh.append(G * gs + Rs)
        Cs.append(float(max(math.sqrt(sum(C(s, i) * F[i][t] ** 2 for i in range(s + 1))) for t in range(3))))
    stored = R["method_b"]["C_upper"]
    rel = [abs(x - y) / y for x, y in zip(Cs, stored)]
    print(json.dumps(dict(file=path, recomputed=Cs, stored=stored, max_rel_diff=max(rel))))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
