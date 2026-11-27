"""Route CP: order-3 tail smallness rho_3 at the single-harmonic data (independent enclosure; d plays no role).

At t = a = 2 (tau0 = -log 2): Z(tau0) = (V - 1/2, W, X, Y) = (0, -2 eps sin th, 0, 2 e^{1/5} eps e^{eps cos th} cos th).
||W||_{H^3}^2 = 16 eps^2 exactly. With e^{x cos th} = sum_k I_k(x) e^{ik th}, the coefficients of
g = e^{eps cos th} cos th are g_k = (I_{k-1}(eps) + I_{k+1}(eps))/2, and
I_k(x) = sum_m (x/2)^{2m+|k|} / (m! (m+|k|)!) has nonnegative terms increasing in x. So ||Y||_{H^3} is nondecreasing in
eps (monotonicity), and one evaluation at eps_max with outward rounding bounds rho_3 on all of (0, eps_max].
Truncation: |k| <= KMAX, m <= MMAX, with tails I_k(x) <= (x/2)^{|k|} e^{x^2/4} / |k|! and the geometric m-tail.
rho_3 = ||Z||_{H^3} / delta_3, delta_3 = min(v*, 1 - v*)/(16 A_3) (route 1's delta_s).

usage: python -B cp_tail.py > out/cp_tail.json
"""
import json
import math
import os
import sys
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)
import h2c_lib  # noqa: E402,F401  (paths, iv precision)
from r1_common import iv, ivq, delta_s, up, down  # noqa: E402

KMAX, MMAX = 30, 25


def I_k(x, k):
    k = abs(k)
    tot = iv.mpf(0)
    for m in range(MMAX + 1):
        tot += (x / 2) ** (2 * m + k) / (math.factorial(m) * math.factorial(m + k))
    last = (x / 2) ** (2 * MMAX + k) / (math.factorial(MMAX) * math.factorial(MMAX + k))
    q = (x / 2) ** 2
    tail = last * q / (1 - q)            # ratio of consecutive terms <= (x/2)^2
    return tot + iv.mpf([0, tail.b])


def rho3(eps_q):
    x = ivq(eps_q)
    E5 = iv.exp(ivq(Fraction(1, 5)))
    W2 = 16 * x ** 2
    g2 = iv.mpf(0)
    for k in range(-KMAX, KMAX + 1):
        gk = (I_k(x, k - 1) + I_k(x, k + 1)) / 2
        g2 += (1 + iv.mpf(k) ** 2) ** 3 * gk ** 2
    # tail |k| > KMAX: g_k <= (x/2)^{|k|-1} e^{x^2/4}/(|k|-1)!  (I_{k-1} dominates); sum bounded by twice a geometric series
    k0 = KMAX + 1
    term = ((x / 2) ** (k0 - 1) * iv.exp(x ** 2 / 4) / math.factorial(k0 - 1)) ** 2 * (1 + iv.mpf(k0) ** 2) ** 3
    g2 += iv.mpf([0, (4 * term).b])
    Y2 = (2 * E5 * x) ** 2 * g2
    Z = iv.sqrt(W2 + Y2)
    d3 = delta_s(3, Fraction(1, 2))
    return dict(eps=str(eps_q), Z_H3_upper=float(up(Z)), Z_over_eps_upper=float(up(Z / x)), delta3_lower=float(down(d3)),
                rho3_upper=float(up(Z / d3)), rho3_lower=float(down(Z / d3)),
                tail_radius_lower=float(down(d3 * iv.sqrt(1 - (Z / d3) ** 2) / 2)) if (Z / d3).b < 1 else None,
                margin_1_minus_rho3_lower=float(down(1 - Z / d3)))


if __name__ == "__main__":
    rows = [rho3(Fraction(e)) for e in ("1/10000", "3/10000", "31/100000", "323/1000000", "3231/10000000", "3232/10000000")]
    print(json.dumps(dict(method=__doc__.split("\n\n")[0], monotone_in_eps=True, rows=rows), indent=1))
