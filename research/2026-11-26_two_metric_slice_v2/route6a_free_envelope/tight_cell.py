"""Margin cells: cert_fe.cell with the free-envelope refinement pushed to a higher threshold, so that the certified kappa_fe
reflects the real size of the bound rather than the stopping rule. The certificate logic is cert_fe's, unchanged: the box
threshold is raised to max(lam_target, FRAC * R_float) and, if that fails, the ordinary lam_target is used.

Usage: python -B tight_cell.py EPS NSUB FRAC d1:d2 [d1:d2 ...] > out.json
"""
import json
import sys
from fractions import Fraction

import mpmath

import cert_fe as F

_last = {}
_fit = F.fit_logu
_kfe = F.kappa_fe_sub


def fit_logu(*a, **k):
    c, Rf, lam = _fit(*a, **k)
    _last["Rf"] = Rf
    return c, Rf, lam


def kappa_fe_sub(D, g, c, lam_target, dc, **kw):
    hi = max(lam_target, mpmath.mpf(FRAC * _last.get("Rf", 0.0)))
    if hi > lam_target:
        r, info = _kfe(D, g, c, hi, dc, **kw)
        if r is not None:
            info = dict(info, threshold=float(hi))
            return r, info
    return _kfe(D, g, c, lam_target, dc, **kw)


F.fit_logu = fit_logu
F.kappa_fe_sub = kappa_fe_sub

if __name__ == "__main__":
    eps_max, nsub, FRAC = Fraction(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    cells = []
    for spec in sys.argv[4:]:
        lo, hi = (Fraction(x) for x in spec.split(":"))
        r = F.cell(lo, hi, eps_max, nsub)
        print(json.dumps(dict(cell=r["cell"], holds=r["holds"], ratio=r.get("ratio_lower"), kappa=r.get("kappa_lower"),
                              sec=round(r["wall_seconds"], 1))), file=sys.stderr, flush=True)
        cells.append(r)
    print(json.dumps(dict(meta=F.meta(), eps_set=f"(0, {eps_max}]", frac=FRAC, cells=cells), indent=1))
