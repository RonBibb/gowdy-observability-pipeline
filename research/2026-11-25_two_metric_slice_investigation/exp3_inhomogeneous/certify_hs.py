"""Interval bound for the extra top-order constant of the H^s reverse estimate.

Commuting d_th^s through Z_tt - Z_thth + 2 w_t J Z_t - 2 w_th J Z_th + M_0 Z = 0 leaves one top-order
zeroth-order term, -2 s (d_th omega_th) J d_th^s Z; all other commutators act on lower derivatives.
The H^s estimate therefore needs (ernst-reverse) with D_0 replaced by D_0 + 2 s sup|d_th omega_th|.
omega_th = q w_t / F(w), so d_th omega_th = q (w_tth - w_t P_w w_th) / F.

Usage: python -B certify_hs.py <workers> <N_t> <N_th> <certificate_reverse.json> > certificate_hs.json
"""
import json
import math
import platform
import sys
import time
from multiprocessing import Pool

from certify_reverse import (iv, A, K0, EPS, Q, delay, seed_box, seed_geodesic, up, down, verdict)


def strip(args):
    i, n_t, n_th = args
    d = delay(16)
    h = d / n_t
    t_mid = A + (i + iv.mpf(0.5)) * h
    u, uprime = seed_box(t_mid, h / 2)
    worst = 0.0
    two_pi = 2 * iv.pi
    for j in range(n_th):
        TH = iv.mpf([(two_pi * j / n_th).a, (two_pi * (j + 1) / n_th).b])
        cosk, sink = iv.cos(K0 * TH), iv.sin(K0 * TH)
        w = EPS * u * cosk
        w_t = EPS * uprime * cosk
        w_th = -EPS * K0 * u * sink
        w_tth = -EPS * K0 * uprime * sink
        F, Pw = seed_geodesic(w)
        dom = Q * (w_tth - w_t * Pw * w_th) / F
        worst = max(worst, up(abs(dom).b))
    return worst


if __name__ == "__main__":
    workers, n_t, n_th, cert_path = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    t0 = time.time()
    with Pool(workers) as pool:
        sup_dom = max(pool.map(strip, [(i, n_t, n_th) for i in range(n_t)]))
    cert = json.load(open(cert_path))
    out = {"platform": platform.platform(), "boxes": {"t": n_t, "theta": n_th},
           "sup_abs_dtheta_omega_theta_upper": sup_dom, "analytic_estimate_q_eps_k0_over_a": 0.37 * 0.12 * 4 / 1.6,
           "rows": []}
    for s in (1, 2):
        D0s = cert["D0_upper"] + 2 * s * sup_dom
        for key, m in (("primary", 16), ("secondary", 48)):
            v = verdict(cert[key]["s_2d"]["certified_bound"], D0s, cert["D1_used"], delay(m))
            out["rows"].append({"sobolev_s": s, "delay": key, "D0_s_upper": D0s, **v})
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
