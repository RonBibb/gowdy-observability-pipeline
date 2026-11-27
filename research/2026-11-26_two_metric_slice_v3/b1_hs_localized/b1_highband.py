"""Route B1: certified frequency-localized lower bound of the level-s T operator on the high band (interval).

For gamma with Fourier support in |k| > K0 (K0 >= 1), the true level-s operator T(gamma) = (q Z(a), <Z_t(a), nu_a>)
(true propagator, data (0, gamma n_c) at c) satisfies, for i = 0..s,
    ||d^i T gamma|| >= kQ_i ||d^i gamma||,
    kQ_i = kappa - G sum_{j>=1} C(i,j) N^(j) K0^{-j} - G d2 sum_{j>=1} C(i,j) K^(j) Eh_{i-j}
                 - sum_{j>=1} C(i,j) N_a^(j) Eh_{i-j},
    Eh_m <= G (nu_m K0^{m-i} + d2 sum_{j>=1} C(m,j) K^(j) Eh_{m-j}) (relative to ||d^i gamma||),
    nu_m = sum_r C(m,r) N^(r) K0^{-r}   (||d^m (gamma n_c)|| <= nu_m K0^{m-i} ||d^i gamma||),
hence ||T gamma||_{H^s} >= min_i kQ_i ||gamma||_{H^s} and ||T gamma||_{H^s} >= (min_i kQ_i / max_i nu_i) ||gamma n_c||_{H^s}.
Inputs: kappa, G, N^(j) = sup|d^j nu_c|, N_a^(j) = sup|d^j nu_a|, K^(j) (forcing) from the certified H2C halfturn JSON
(this route's control rerun). Proof: DERIVATION_B1.md section 4.

usage: python -B b1_highband.py CONTROL_JSON > out/highband_e<..>.json
"""
import json
import math
import sys

import mpmath
from mpmath import iv

iv.dps = 40


def up(x):
    return iv.mpf(math.nextafter(float(x), math.inf))


def lo(x):
    return iv.mpf(math.nextafter(float(x), -math.inf))


def main(ctrl):
    J = json.load(open(ctrl))
    kap = lo(J["kappa_lower"])
    G = up(J["G0_upper"])
    N = [iv.mpf(1)] + [up(x) for x in J["terminal"]["N_nu_c_upper"]]
    Na = [iv.mpf(1)] + [up(x) for x in J["initial"]["N_nu_a_upper"]]
    K = [iv.mpf(0)] + [up(x) for x in J["K"][1:]]
    d2 = iv.mpf(7859) / 5000
    rows = []
    for K0 in (64, 128, 256, 512, 1024, 2048):
        k0 = iv.mpf(K0)
        rec = dict(K0=K0, levels=[])
        for s in range(4):
            kq_i, nu_i = [], []
            for i in range(s + 1):
                nu = [sum((math.comb(m, r) * N[r] / k0 ** r for r in range(m + 1)), iv.mpf(0)) for m in range(i + 1)]
                Eh = []
                for m in range(i + 1):
                    val = G * (nu[m] * k0 ** (m - i) + d2 * sum((math.comb(m, j) * K[j] * Eh[m - j] for j in range(1, m + 1)), iv.mpf(0)))
                    Eh.append(val)
                term_n = G * sum((math.comb(i, j) * N[j] / k0 ** j for j in range(1, i + 1)), iv.mpf(0))
                term_f = G * d2 * sum((math.comb(i, j) * K[j] * Eh[i - j] for j in range(1, i + 1)), iv.mpf(0))
                term_a = sum((math.comb(i, j) * Na[j] * Eh[i - j] for j in range(1, i + 1)), iv.mpf(0))
                kq_i.append(kap - term_n - term_f - term_a)
                nu_i.append(nu[i])
            kmin = min(float(x.a) for x in kq_i)
            nmax = max(float(x.b) for x in nu_i)
            rec["levels"].append(dict(s=s, kQ_i_lower=[float(x.a) for x in kq_i], nu_i_upper=[float(x.b) for x in nu_i],
                                      kQ_gamma_form_lower=kmin,
                                      kQ_g_form_lower=float((iv.mpf(kmin) / iv.mpf(nmax)).a) if kmin > 0 else kmin))
        rows.append(rec)
    return dict(control_json=ctrl, kappa_lower=float(kap.a), G_upper=float(G.b), rows=rows,
                statement="for gamma with Fourier support in |k| > K0: ||T gamma||_{H^s} >= kQ ||gamma||_{H^s} "
                          "(gamma form) and >= kQ_g ||gamma n_c||_{H^s} (g form); true operator, every d in the cell",
                label="interval-certified (outward-rounded arithmetic on certified H2C enclosures)")


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
