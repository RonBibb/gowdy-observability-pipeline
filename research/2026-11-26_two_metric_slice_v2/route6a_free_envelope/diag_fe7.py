"""Diagnostic (not a certificate): fit and interval cost of the free-envelope bound on one delay sub-cell.
Usage: python -B diag_fe.py EPS d1 d2 lam_target [J ...]
"""
import sys
import time
from fractions import Fraction

import mpmath
import numpy as np

import cert_fe as F
import cert_homog_tight as CT
from cert_homog import Mode, iv, ivq

em = ivq(Fraction(sys.argv[1]))
d1, d2 = Fraction(sys.argv[2]), Fraction(sys.argv[3])
lam_t = mpmath.mpf(sys.argv[4])
Js = [int(x) for x in sys.argv[5:]] or [16, 32]
tiles = CT.tiles_on(F.A + d2)
bs = CT.bootstrap(tiles, em)
m = Mode(1, 1, 0, int((d2 + 2 * F.CH.H) // F.CH.H) + 1)
D = iv.mpf([ivq(d1).a, ivq(d2).b])
g = F.subcell_background(D, m, bs, em)
dm = float((d1 + d2) / 2)
args = (dm, float(g["Ac"].mid), float(g["Bc"].mid), float(g["Ea"].mid), float(g["rho"].b), float(g["rho_a"].b))
print("rho", float(g["rho"].b), "B_c", float(g["Bc"].mid), "A", float(g["Ac"].mid), flush=True)
for J in Js:
    t = time.time()
    c, Rf, lam = F.fit_logu(*args, J=J, adaptJ=False, rD=float(d2 - d1) / 2)
    print("J", J, "fit sec", round(time.time() - t, 1), "Rf", Rf, "worst-case bottom", lam, "max|c|", float(np.abs(c).max()), flush=True)
    t = time.time()
    r, info = F.kappa_fe_sub(D, g, c, lam_t, (d1 + d2) / 2, n0=256, max_eval=6000)
    print("   interval:", r if r is None else float(r), info, "sec", round(time.time() - t, 1), flush=True)
