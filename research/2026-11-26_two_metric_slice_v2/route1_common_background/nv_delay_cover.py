"""Certified delay intervals for the regular-time test on the primary background (route 1, v2).

Each closed delay interval [lo, hi] gets one interval certificate valid for every delay in it and every
eps in (0, eps_max] (nv_certificate.certify with delay 'lo:hi'). Failing intervals are halved down to a
minimum width; the output lists the certified intervals and the uncertified remainder.

Usage: python -B nv_delay_cover.py lo hi width min_width [eps_max] > nv_delay_cover.json

A failed assertion (s_2d bound >= 1) is refined like a near miss: at short delays 1 - s0 ~ 1.4 d^2 is small, so the
delay width and the remainder term 2 eps r*/min|L| must both be small against it; shorter delays need a smaller eps_max.
"""
import json
import sys
import time
from fractions import Fraction

from nv_certificate import certify


def merge(intervals):
    out = []
    for lo, hi, r in sorted(intervals):
        if out and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi, min(out[-1][2], r))
        else:
            out.append((lo, hi, r))
    return out


if __name__ == "__main__":
    lo, hi, w, wmin = (Fraction(x) for x in sys.argv[1:5])
    em = Fraction(sys.argv[5]) if len(sys.argv) > 5 else Fraction(3, 10000)
    K, a, ph, ep = 1, Fraction(2), Fraction(1, 5), min(em, Fraction(1, 10000))
    t0 = time.time()
    queue = []
    x = lo
    while x < hi:
        queue.append((x, min(x + w, hi)))
        x += w
    good, bad, n = [], [], 0
    while queue:
        l, h = queue.pop(0)
        n += 1
        try:
            o = certify(K, a, ph, em, ep, f"{l}:{h}", s_list=(3,))
            rt = o["regular_time_uniform_eps_max"]
            ok = rt["inequality"]["holds"]
            r = rt["inequality"]["ratio_lower"]
            epsC = rt["eps_times_C_lam"]
        except AssertionError:
            ok, r, epsC = False, None, None
        print(json.dumps({"lo": float(l), "hi": float(h), "ok": ok, "ratio": r}), file=sys.stderr, flush=True)
        if ok:
            good.append((l, h, r, epsC))
        elif h - l > wmin and (r is None or r > 0.95):
            # refine only where the bound is close (or s_2d >= 1 from the delay width at short delays)
            m = (l + h) / 2
            queue[:0] = [(l, m), (m, h)]
        else:
            bad.append((l, h, r))
    merged = merge([(l, h, r) for l, h, r, _ in good])
    out = {"parameters": {"K": K, "a": str(a), "P_h(a)": str(ph), "eps_set": f"(0, {em}]", "cover": [str(lo), str(hi)],
                          "initial_width": str(w), "min_width": str(wmin)},
           "certificates_run": n,
           "certified_intervals_merged": [{"lo": str(l), "hi": str(h), "lo_float": float(l), "hi_float": float(h),
                                           "min_ratio_lower": r} for l, h, r in merged],
           "uncertified_intervals": [{"lo": str(l), "hi": str(h), "lo_float": float(l), "hi_float": float(h),
                                      "ratio_lower": r} for l, h, r in bad],
           "per_interval": [{"lo": float(l), "hi": float(h), "ratio_lower": r, "eps_times_C_lam_upper": c} for l, h, r, c in good],
           "wall_seconds": time.time() - t0}
    print(json.dumps(out, indent=1))
