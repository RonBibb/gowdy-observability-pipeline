#!/usr/bin/env python3
"""Route B6: the coefficient of the proved weak-L1 bound |{d in [0.04, 2.96] : C_v(d,0) > M}| <= S(M).

usage: python -B b6_measure_coeff.py OUT.json
S(M) is the bound of DERIVATION_B6.md section 2.3(c) (the same terms as b6_delay_map.py):
  S(M) = sum_k [(D g_k + 2 r_k)/pi + 1] 2 r_k / h_k + s0(M),  r_k = rho_k/M,  rho_k = (pi/2) (c_max/pi)^{1/2} k^{-3/2},
  g_k = k + 1/(32k) + 1/(64k^2),  h_k = k - 1/(64k^2),  D = 2.92,  c_max = 4.96,
  s0(M) = max(0, 2(exp(1/(sqrt2 M)) - 1) - 0.04)  (the k = 0 mode; zero for M >= M0 = 1/(sqrt2 ln 1.02) = 35.70).
So M S(M) = a + b/M + M s0(M), with a = sum [D g_k/pi + 1] 2 rho_k/h_k and b = sum 4 rho_k^2/(pi h_k), and M S(M) is
decreasing for M >= M0. Sums to K = 2e5 in floating point plus the integral tail bound; a 1e-6 relative margin is added.
"""
import json
import math
import sys

D, cmax, K = 2.92, 4.96, 200000
pref = (math.pi / 2) * math.sqrt(cmax / math.pi)
a = b = 0.0
for k in range(1, K + 1):
    rho = pref * k ** -1.5
    g = k + 1 / (32 * k) + 1 / (64 * k * k)
    h = k - 1 / (64 * k * k)
    a += (D * g / math.pi + 1) * 2 * rho / h
    b += 4 * rho * rho / (math.pi * h)
tail_a = (D / math.pi * (1 + 1e-9) + 1 / K) * 2 * pref * 2 / math.sqrt(K)   # sum_{k>K} k^-3/2 <= 2/sqrt(K)
tail_b = 4 * pref ** 2 / math.pi * (1 / (3 * K ** 3)) * 1.01                 # sum_{k>K} k^-4 <= 1/(3K^3)
a = (a + tail_a) * (1 + 1e-6)
b = (b + tail_b) * (1 + 1e-6)
M0 = 1 / (math.sqrt(2) * math.log(1.02))


def S(M):
    s0 = max(0.0, 2 * (math.exp(1 / (math.sqrt(2) * M)) - 1) - 0.04)
    return a / M + b / (M * M) + s0


out = {"doc": __doc__.split("\n\n")[0], "a": a, "b": b, "M0_k0_mode": M0,
       "coefficient_for_M_ge_M0": a + b / M0, "coefficient_for_M_ge_50": a + b / 50, "coefficient_for_M_ge_100": a + b / 100,
       "evaluated": {str(M): {"S": S(M), "M_times_S": M * S(M)} for M in (10, 20, 25, 30, 35.7, 36, 50, 100, 200, 500, 1000, 10000)},
       "statement": ("|{d in [0.04, 2.96] : C_v(d,0) > M}| <= (a + b/M)/M <= %.4f/M for every M >= %.2f, and <= %.4f/M for every "
                     "M >= 50; below M0 the k = 0 mode adds s0(M) (S(25) = %.4f, S(20) = %.4f)"
                     % (a + b / M0, M0, a + b / 50, S(25), S(20)))}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
