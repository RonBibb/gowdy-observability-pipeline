"""Route S, wave D: validated first-order low fields (s_lowfields.fields) for a list of even k, both m = k +- 1, saved
exactly (signed mantissa and exponent of every interval endpoint) for s_ri3.py.

usage: python -B s_lowcache.py OUT.json NMAX k [k ...]      (NMAX: largest |n| of the validated mode solutions)
"""
import json
import sys
import time

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
import s_lowfields as LF  # noqa: E402
from mpmath import iv, mpf  # noqa: E402


def enc1(y):
    sg, mn, ex, _ = mpf(y)._mpf_
    return [-int(mn) if sg else int(mn), int(ex)]


def enc(x):
    x = iv.mpf(x)
    return [enc1(x.a), enc1(x.b)]


def main(out, nmax, ks):
    t0 = time.time()
    K_ = HB.constants()
    P1 = LF.RC.P1(LF.CH)
    need = set()
    for k in ks:
        need |= {abs(k) - 1, abs(k) + 1, abs(k)}
    sols = {}
    for n in sorted(x for x in need if x >= 0):
        if n % 2:
            sols[(n, 1, 0)], sols[(n, 0, 1)] = LF.Sol(n, 1, 0), LF.Sol(n, 0, 1)
        elif n >= 2:
            sols[(n, 0, 1)] = LF.Sol(n, 0, 1)
    print(json.dumps({"sols": len(sols), "wall_s": time.time() - t0}), flush=True)
    res = {}
    for k in ks:
        for m in (k + 1, k - 1):
            r = LF.fields(k, m, P1, sols, K_)
            res[f"{k},{m}"] = {"rho_im": enc(r["rho_im"]), "v": {b: enc(r["v"][b]) for b in ("Pg", "Ph", "Qg", "Qh")}}
        print(json.dumps({"k": k, "wall_s": time.time() - t0}), flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]])
