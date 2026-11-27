#!/usr/bin/env python3
"""Route B6: cross-check of a kernel cell with route 6R's validated Taylor stepper (imported read-only).

usage: python -B b6_kernel_xcheck.py KERNEL.json OUT.json [WIDEN]
Evaluates u_k(2 + d) at the two rational cell endpoints of KERNEL.json with ref6_speed_symbol.u_iv (validated Taylor steps of
t y'' + y' + k^2 t y = 0, ref_homog_cell), and, if those enclosures are too wide to resolve the sign, at the endpoints of the
cell widened by WIDEN on each side (default 1e-20).
"""
import json
import sys
from fractions import Fraction as Fr

sys.path.insert(0, "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/referee_route6")
import ref6_speed_symbol as R6  # noqa: E402
from mpmath import iv, mp  # noqa: E402


def point(q):
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def sign(x):
    return 1 if x.a > 0 else (-1 if x.b < 0 else 0)


def main(kj, outp, widen=Fr(1, 10 ** 20)):
    K = json.load(open(kj))
    k = K["k"]
    dlo, dhi = Fr(K["cell"][0]), Fr(K["cell"][1])
    out = {"k": k, "source": kj, "ref6_iv_dps": iv.dps, "tries": []}
    for tag, (a, b) in (("cell", (dlo, dhi)), ("widened", (dlo - widen, dhi + widen))):
        ua = R6.u_iv(k, 2 + point(a))
        ub = R6.u_iv(k, 2 + point(b))
        rec = {"which": tag, "d_lo": str(a), "d_hi": str(b), "u_at_lo": [mp.nstr(ua.a, 12), mp.nstr(ua.b, 12)],
               "u_at_hi": [mp.nstr(ub.a, 12), mp.nstr(ub.b, 12)], "sign_lo": sign(ua), "sign_hi": sign(ub),
               "sign_change_certified": sign(ua) * sign(ub) == -1}
        out["tries"].append(rec)
        if rec["sign_change_certified"]:
            break
    out["agrees"] = any(t["sign_change_certified"] for t in out["tries"])
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Fr(sys.argv[3]) if len(sys.argv) > 3 else Fr(1, 10 ** 20))
