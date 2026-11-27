"""Relative-width grow towards an arbitrary centre (either direction), using cert_fe.cell unchanged.

Usage: python -B growrel_center.py EPS START CENTER W0 F0 FMIN NSUB [--ckpt=path] > out.json
Cells [l, h] move from START towards CENTER with width min(W0, F |d - CENTER|), dyadic endpoints; F halves on failure, the run
stops when F < FMIN. CENTER only sizes the cells.
"""
import json
import math
import sys
import time
from fractions import Fraction

import cert_fe as F


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ckpt = None
    for fl in sys.argv[1:]:
        if fl.startswith("--ckpt="):
            ckpt = fl.split("=", 1)[1]
    eps_max, start, center, w0, f0, fmin = (Fraction(x) for x in args[:6])
    nsub = int(args[6])
    up = center > start
    d, f, cells, t0, last_fail = start, f0, [], time.time(), None
    while True:
        w = min(w0, f * abs(center - d))
        if up:
            h = Fraction(math.ceil((d + w) * 2 ** 36), 2 ** 36)
            lo, hi = d, h
        else:
            lo_ = Fraction(math.floor((d - w) * 2 ** 36), 2 ** 36)
            lo, hi = lo_, d
        try:
            r = F.cell(lo, hi, eps_max, nsub)
            ok = r["holds"]
        except AssertionError as exc:
            r, ok = {"cell": [str(lo), str(hi)], "error": str(exc)}, False
        print(json.dumps(dict(cell=[str(lo), str(hi)], d=[float(lo), float(hi)], holds=ok, ratio=r.get("ratio_lower"),
                              kappa=r.get("kappa_lower"), target=r.get("target"), sec=round(r.get("wall_seconds", 0), 1))),
              file=sys.stderr, flush=True)
        if ok:
            cells.append(r)
            d = hi if up else lo
            f = min(2 * f, f0)
            if ckpt:
                with open(ckpt, "w") as fh:
                    json.dump(dict(partial=True, eps_set=f"(0, {eps_max}]", cells=cells), fh)
        else:
            last_fail = r
            f = f / 2
            if f < fmin:
                break
    span = [min(Fraction(c["cell"][0]) for c in cells), max(Fraction(c["cell"][1]) for c in cells)] if cells else None
    print(json.dumps(dict(meta=F.meta(), eps_set=f"(0, {eps_max}]",
                          growrel_center=dict(start=str(start), center=str(center), w0=str(w0), f0=str(f0), fmin=str(fmin),
                                              nsub=nsub),
                          certified_interval=[str(span[0]), str(span[1]), float(span[0]), float(span[1])] if span else None,
                          last_failure=last_fail, cells=cells, wall_seconds=time.time() - t0), indent=1))


if __name__ == "__main__":
    main()
