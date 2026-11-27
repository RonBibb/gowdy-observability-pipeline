"""Route S, S-c ingredient 1: an interval-certified lower bound for the eps = 0 readings of odd modes at d = pi/2.

Order-zero norms (wave 4). At eps = 0 the readings are diagonal in (channel, k):
  odd Q mode k: OQ only, gain <k> (a/c)^{1/2} |sin(k pi/2)| / k = (a/c)^{1/2} <k>/k >= (a/c)^{1/2} (exact);
  odd P mode k: OP = <k> u_k(c), Rc = ik u_k(c), gain |u_k(c)| (1 + 2k^2)^{1/2},
     u_k(c) = pi (J0(2k) Y0(kc) - Y0(2k) J0(kc))  (u(2) = 0, u'(2) = 1).
P and Q readings of one odd mode sit in different channels, so the odd block's smallest singular value is
gamma = min over odd k of min(gain_P(k), gain_Q(k)).
- k <= K0: u_k(c) enclosed by the referee's validated Taylor integration (ref6_speed_symbol.u_iv, imported read-only).
- k > K0: the referee's odd-k lemma (route 6 NOTES 13:19Z): |w_k(c)| >= (1 - mu B_k (1/a - 1/c)/k)/k with u_k = (a/c)^{1/2} w_k,
  mu = 1/4, B_k = exp(mu (1/a - 1/c)/(2k)); so gain_P >= (a/c)^{1/2} sqrt2 (1 - mu B_{K0+1} (1/a - 1/c)/(K0+1)).

usage: python -B s_gap.py OUT.json [K0]
"""
import json
import sys
import time

V2 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2"
sys.path.insert(0, f"{V2}/referee_route6")
import ref6_speed_symbol as RS  # noqa: E402
from mpmath import iv  # noqa: E402


def main(out, K0=64):
    t0 = time.time()
    C = 2 + iv.pi / 2
    A = iv.mpf(2)
    rq = iv.sqrt(A / C)
    rows = []
    gmin = None
    for k in range(1, K0 + 1, 2):
        u = RS.u_iv(k, C)
        g = abs(u) * iv.sqrt(1 + 2 * iv.mpf(k * k))
        gq = rq * iv.sqrt(1 + iv.mpf(k * k)) / k
        rows.append({"k": k, "gain_P": [float(g.a), float(g.b)], "gain_Q": [float(gq.a), float(gq.b)]})
        lo = min(g.a, gq.a)
        gmin = lo if gmin is None else min(gmin, lo)
    mu = iv.mpf(1) / 4
    inv = 1 / A - 1 / C
    k1 = K0 + 1
    Bk = iv.exp(mu * inv / (2 * k1))
    tailP = rq * iv.sqrt(2) * (1 - mu * Bk * inv / k1)
    tail = min(tailP.a, rq.a)
    gamma = min(gmin, tail)
    res = {"K0": K0, "rows": rows, "min_k_le_K0_lower": float(gmin), "tail_P_lower": float(tailP.a),
           "Q_exact_lower": float(rq.a), "gamma_lower": float(gamma),
           "label": "interval-certified for k <= K0 (validated Taylor enclosures); tail by the referee's proved odd-k lemma",
           "wall_s": time.time() - t0}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64)
