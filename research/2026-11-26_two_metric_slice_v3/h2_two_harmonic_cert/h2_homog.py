"""Homogeneous-reference variant of the reverse inequality on route 1's background (route 2, wave 3).

See DERIVATION_homogeneous_reference.md. On a delay cell [d1, d2] (every delay in it), for every eps in (0, eps_max]:
    sqrt((1 - s_2d)/2) - Delta  >  B (exp(B d2 (D1 + d2 D0r)) - 1),
    B     = exp(max(1, mu (d2/a)^2) / 2),  mu = 1/4  (transfer bound of the reference propagation, energy lemma),
    Delta = sup_k q_k |S1_k - Sfl_k|            (Bessel-0 against flat free value, component 1; component 2 is flat),
    D0r   = sup ||M0 - diag(1/4, 0)/t^2||        (only the O(eps) remainder of M0),
    D1    = 2 sup |omega|.
Background quantities (leading tangent ellipse, s0 via x-bisection, remainder bootstrap, vbar, xbar, D1) follow route 1's
refereed nv_certificate.py, imported or reproduced from route1_common_background/ (read-only; python -B).
Seed modes are integrated by validated Taylor steps (route 1's Bessel0Series per step, basis data, interval data
combined linearly).

Usage:
  python -B cert_homog.py control                      > homog_control.json
  python -B cert_homog.py cells d1:d2 [d1:d2 ...]      > homog_cells.json     (rational endpoints, width < 1/4)
"""
import json
import math
import os
import platform
import sys
import time
from fractions import Fraction

ROUTE1 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route1_common_background"  # H2 copy: absolute path to route 1 (read-only)
sys.path.insert(0, os.path.abspath(ROUTE1))

import mpmath  # noqa: E402

from nv_certificate import leading_s0_x  # noqa: E402
from r1_common import Bessel0Series, Mt_norm, iv, ivq, ivstr, reverse_inequality, up, down  # noqa: E402

K = 1
A_FR = Fraction(2)
PH = Fraction(1, 5)
EPS_MAX = Fraction(3, 10000)
MU = Fraction(1, 4)
H = Fraction(1, 4)          # Taylor step
KMAX = 48                   # modes computed exactly; k > KMAX by the analytic tail bound

a_iv = ivq(A_FR)
eph = iv.exp(ivq(PH))
ep0 = eph * iv.sqrt(a_iv)
_series_cache = {}


def series(t0, k, basis):
    key = (t0, k, basis)
    if key not in _series_cache:
        R = 2 * H
        L = int(3 * k * float(R)) + 45
        y0, y1 = (1, 0) if basis == 0 else (0, 1)
        _series_cache[key] = Bessel0Series(t0, k, y0, y1, L=L, R=R)
    return _series_cache[key]


def advance(y, yp, t0, k, x):
    """(y, y') at t0 + x from data (y, y') at the rational point t0; x rational or an interval, |x| < 2H."""
    s0, s1 = series(t0, k, 0), series(t0, k, 1)
    xv = x if isinstance(x, mpmath.ctx_iv.ivmpf) else ivq(x)
    p0, dp0 = s0.eval(xv)
    p1, dp1 = s1.eval(xv)
    return y * p0 + yp * p1, y * dp0 + yp * dp1


class Mode:
    """Validated solution of t y'' + y' + k^2 t y = 0 forward from a with rational data, on the grid a + j H."""

    def __init__(self, k, y0, y1, jmax):
        self.k = k
        self.grid = [(ivq(y0), ivq(y1))]
        for j in range(jmax):
            y, yp = self.grid[-1]
            self.grid.append(advance(y, yp, A_FR + j * H, k, H))

    def at(self, x):
        """(y, y') at t = a + x, x rational or an interval inside [J H, (J+1) H] for one J."""
        if isinstance(x, mpmath.ctx_iv.ivmpf):
            J = int(math.floor(float(x.a) / float(H)))
            lo = x - ivq(J * H)
            assert lo.a >= 0 and lo.b < 2 * float(H)
        else:
            J = int(x // H)
            lo = x - J * H
        y, yp = self.grid[J]
        return advance(y, yp, A_FR + J * H, self.k, lo)


def delta_bound(d1, d2, B):
    """Delta over the delay cell [d1, d2]: max_k q_k |e_k(c)|, e_k = w1_k - wfl_k (forward Green's functions)."""
    dm = (d1 + d2) / 2
    hcell = d2 - d1
    c1, cm = A_FR + d1, A_FR + dm
    jmax = int((d2 + 2 * H) // H) + 1
    D1i, D2i = ivq(d1), ivq(d2)
    mu = ivq(MU)
    # mean-value term: |e_k'| <= mu d B / (a c q_k) on [a, c]
    mv = ivq(hcell) / 2 * mu * D2i * B / (a_iv * ivq(c1))
    terms = {}
    # k = 0 in closed form: e_0 = d - sqrt(a c) log(c/a), q_0 = 1/d (every d in the cell)
    Dc = iv.mpf([D1i.a, D2i.b])
    Cc = a_iv + Dc
    e0 = Dc - iv.sqrt(a_iv * Cc) * iv.log(Cc / a_iv)
    terms[0] = (abs(e0) / Dc).b
    for k in range(1, KMAX + 1):
        m = Mode(k, 0, 1, jmax)
        y, _ = m.at(dm)
        w1 = iv.sqrt(ivq(cm) / a_iv) * y                    # data w(a) = 0, w'(a) = 1
        wfl = iv.sin(k * ivq(dm)) / k
        qk = max(float(up(1 / D1i)), float(k))
        terms[k] = (ivq(Fraction(qk)) * abs(w1 - wfl) + mv).b if qk == k else (iv.mpf(qk) * abs(w1 - wfl) + mv).b
    tail = (B * mu * D2i / (a_iv * ivq(c1) * (KMAX + 1))).b
    kstar = max(terms, key=lambda k: terms[k])
    return max(max(terms.values()), tail), {"k_at_max": kstar, "per_k_upper": {str(k): float(v) for k, v in terms.items()},
                                             "tail_upper": float(tail), "mean_value_term": float(mv.b)}


def background(d_iv, c_iv, p_c):
    """Route 1's leading ellipse, s0 (x-bisection), remainder bootstrap, and the eps_max quantities."""
    A_c = c_iv * K * p_c
    B_c = K * ep0 * iv.sqrt(c_iv) * iv.cos(K * d_iv)
    m_L = iv.mpf(min(abs(A_c).a, abs(B_c).a))
    assert m_L.a > 0, "tangent ellipse degenerate on the cell"
    DS = abs(A_c ** 2 - B_c ** 2) / (A_c ** 2 + B_c ** 2)
    s0_analytic = (abs(iv.cos(2 * K * d_iv)) + DS) / (1 - DS)
    thin = (d_iv.b - d_iv.a) == 0
    if thin:
        chk = leading_s0_x(A_c, B_c, K, d_iv)
    else:
        nx = 256
        chk = leading_s0_x(A_c, B_c, K, d_iv, n0=nx, tol=0.0, min_width=2.02 / nx)
    s0_up = min(chk["certified_bound"], up(s0_analytic)) if (1 - DS).a > 0 else chk["certified_bound"]
    # remainder bootstrap (copied from nv_certificate.certify; c an interval, upper ends used)
    em = ivq(EPS_MAX)
    Ba = c_iv * K
    Bb = K * ep0 * iv.sqrt(c_iv)
    F0 = 2 * Bb ** 2 + 2 * Ba * Bb
    F1 = 2 * Bb + Ba
    F2 = iv.mpf(1) / 2
    r_a = 2 * a_iv * K * eph * iv.exp(em)
    lg = iv.log(c_iv / a_iv)
    g = r_a + F0 * lg
    kappa0 = 1 + em * F1
    r_try = up(g * iv.exp(kappa0 * lg)) * 1.001
    r_star = iv.mpf(r_try)
    kappa = 1 + em * F1 + F2 * em ** 2 * r_star
    r_bound = g * iv.exp(kappa * lg)
    assert r_bound.b < r_star.a, "bootstrap does not close"
    s2d = iv.mpf(s0_up) + 2 * em * r_star / m_L
    mU = em * (m_L - em * r_star / 2) / c_iv
    assert (m_L - em * r_star / 2).a > 0
    D1 = 2 * em * K * eph + iv.sqrt(2) * em ** 2 * r_star / a_iv
    vbar = em * c_iv * K + em ** 2 * r_star / 2
    xbar = em * K * ep0 * iv.sqrt(c_iv) + em ** 2 * r_star / 2
    pm = iv.mpf([-1, 1])
    dV, W, X, Y = pm * vbar, pm * vbar, pm * xbar, pm * xbar
    V = iv.mpf(1) / 2 + dV
    sigma = X * (1 - V) + W * Y
    S11 = -2 * X ** 2 + 2 * Y ** 2
    S22 = -(X ** 2 - Y ** 2) - (dV + dV ** 2) + W ** 2
    S12 = V * X - W * Y
    normS = abs(S11 + S22) / 2 + iv.sqrt(((S11 - S22) / 2) ** 2 + S12 ** 2)
    D0r = (abs(sigma) + normS) / a_iv ** 2
    D0_flat = Mt_norm(iv.mpf(1) / 2 + pm * vbar, pm * vbar, pm * xbar, pm * xbar) / a_iv ** 2
    return dict(A_c=ivstr(A_c), B_c=ivstr(B_c), m_L_lower=down(m_L), s0_upper=s0_up, s0_check=chk,
                r_star_over_eps2=r_try, s2d_upper=up(s2d), min_abs_U_theta_c_lower=down(mU),
                min_abs_U_theta_c_over_eps_lower=down((m_L - em * r_star / 2) / c_iv),
                D1_upper=up(D1), D0r_upper=up(D0r), D0_flat_upper=up(D0_flat))


def cell(d1, d2, with_flat=True):
    t0 = time.time()
    d1, d2 = Fraction(d1), Fraction(d2)
    d_iv = iv.mpf([ivq(d1).a, ivq(d2).b]) if d2 > d1 else ivq(d1)
    return _cell(d_iv, d1, d2, t0, with_flat)


def _cell(d_iv, d1, d2, t0, with_flat):
    c_iv = a_iv + d_iv
    jmax = int((d2 + 2 * H) // H) + 1
    p = Mode(K, 1, 0, jmax)                       # p1: p1(a) = 1, p1'(a) = 0
    if d2 > d1:
        p_c, _ = p.at(iv.mpf([ivq(d1).a, ivq(d2).b]))
    else:
        p_c, _ = p.at(d1) if isinstance(d1, Fraction) else p.at(d_iv)
    bg = background(d_iv, c_iv, p_c)
    B = iv.exp(iv.mpf(max(1.0, float(up(ivq(MU) * (ivq(d2) / a_iv) ** 2)))) / 2)
    Delta, dinfo = delta_bound(d1, d2, B)
    S = iv.mpf(bg["s2d_upper"])
    lhs0 = iv.sqrt((1 - S) / 2) if S.b < 1 else iv.mpf(0)
    lhs = lhs0 - iv.mpf(Delta)
    D2i = ivq(d2) if isinstance(d2, Fraction) else d_iv
    rhs = B * (iv.exp(B * D2i * (iv.mpf(bg["D1_upper"]) + D2i * iv.mpf(bg["D0r_upper"]))) - 1)
    out = dict(cell=[str(d1), str(d2)], delay_interval=ivstr(d_iv), background=bg,
               transfer_bound_B=up(B), Delta_upper=float(Delta), Delta_detail=dinfo,
               homogeneous_reference=dict(lhs_lower=down(lhs), free_sup_bound_lower=down(lhs0), rhs_upper=up(rhs),
                                          ratio_lower=down(lhs / rhs) if lhs.a > 0 else None,
                                          holds=bool(lhs.a > rhs.b)))
    if with_flat and bg["s2d_upper"] < 1:
        out["flat_reference_17"] = reverse_inequality(bg["s2d_upper"], bg["D0_flat_upper"], bg["D1_upper"], D2i)
    elif with_flat:
        out["flat_reference_17"] = {"holds": False, "reason": "s_2d bound >= 1 on the cell"}
    out["wall_seconds"] = time.time() - t0
    return out


def control():
    """Route 1's primary delay d = pi/4: flat (17) must reproduce ratio >= 4.2928; the new inequality also checked."""
    t0 = time.time()
    d_iv = iv.pi / 4
    # pi/4 is irrational: use a rational bracket of width 1e-30 for the mode solves and the interval itself elsewhere
    with mpmath.workdps(80):
        lo = Fraction(int(mpmath.floor(mpmath.mpf(d_iv.a) * 10 ** 30)) - 1, 10 ** 30)
        hi = Fraction(int(mpmath.ceil(mpmath.mpf(d_iv.b) * 10 ** 30)) + 1, 10 ** 30)
    assert ivq(lo).b < d_iv.a and ivq(hi).a > d_iv.b
    d_br = iv.mpf([ivq(lo).a, ivq(hi).b])
    res = _cell(d_br, lo, hi, t0, True)
    res["note"] = "delay bracket [pi/4 - 1e-30, pi/4 + 1e-30] treated as an interval cell"
    res["route1_reference"] = {"ratio_lower": 4.292863868492335, "file": "route1_common_background/nv_K1_a2.json"}
    return res


if __name__ == "__main__":
    what = sys.argv[1]
    meta = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, K=K, a=str(A_FR), P_h_a=str(PH),
                vstar="1/2", eps_set=f"(0, {EPS_MAX}]", mu=str(MU), taylor_step=str(H), kmax_exact=KMAX)
    if what == "control":
        print(json.dumps(dict(meta=meta, control=control()), indent=1))
    elif what == "cells":
        out = []
        for spec in sys.argv[2:]:
            lo, hi = spec.split(":")
            r = cell(Fraction(lo), Fraction(hi))
            print(json.dumps(dict(cell=r["cell"], holds=r["homogeneous_reference"]["holds"],
                                  ratio=r["homogeneous_reference"]["ratio_lower"], sec=round(r["wall_seconds"], 1))),
                  file=sys.stderr, flush=True)
            out.append(r)
        print(json.dumps(dict(meta=meta, cells=out), indent=1))
    elif what == "grow":
        # contiguous cells from start towards stop; on failure the width halves; stops below the minimum width
        start, stop, w0, wmin = (Fraction(x) for x in sys.argv[2:6])
        up_dir = stop > start
        d, w, cells, t0 = start, w0, [], time.time()
        last_fail = None
        while True:
            l, h = (d, min(d + w, stop)) if up_dir else (max(d - w, stop), d)
            try:
                r = cell(l, h)
                ok = r["homogeneous_reference"]["holds"]
            except AssertionError as exc:
                r, ok = {"cell": [str(l), str(h)], "error": str(exc)}, False
            print(json.dumps(dict(cell=[str(l), str(h)], holds=ok,
                                  ratio=r.get("homogeneous_reference", {}).get("ratio_lower"))), file=sys.stderr, flush=True)
            if ok:
                cells.append(dict(cell=r["cell"], ratio_lower=r["homogeneous_reference"]["ratio_lower"],
                                  lhs_lower=r["homogeneous_reference"]["lhs_lower"], rhs_upper=r["homogeneous_reference"]["rhs_upper"],
                                  s2d_upper=r["background"]["s2d_upper"], s0_upper=r["background"]["s0_upper"],
                                  Delta_upper=r["Delta_upper"], D0r_upper=r["background"]["D0r_upper"],
                                  D1_upper=r["background"]["D1_upper"],
                                  min_abs_U_theta_c_over_eps_lower=r["background"]["min_abs_U_theta_c_over_eps_lower"],
                                  flat_17_holds=r["flat_reference_17"]["holds"],
                                  flat_17_ratio_lower=r["flat_reference_17"].get("ratio_lower")))
                d = h if up_dir else l
                if d == stop:
                    break
                w = min(2 * w, w0)
            else:
                last_fail = r if "error" in r else dict(cell=r["cell"], s2d_upper=r["background"]["s2d_upper"],
                                                        s0_upper=r["background"]["s0_upper"],
                                                        m_L_lower=r["background"]["m_L_lower"],
                                                        Delta_upper=r["Delta_upper"],
                                                        lhs_lower=r["homogeneous_reference"]["lhs_lower"],
                                                        rhs_upper=r["homogeneous_reference"]["rhs_upper"])
                w = w / 2
                if w < wmin:
                    break
        span = [min(Fraction(c["cell"][0]) for c in cells), max(Fraction(c["cell"][1]) for c in cells)] if cells else None
        print(json.dumps(dict(meta=meta, grow=dict(start=str(start), stop=str(stop), w0=str(w0), wmin=str(wmin)),
                              certified_interval=[str(span[0]), str(span[1]), float(span[0]), float(span[1])] if span else None,
                              reached_stop=(d == stop), last_failure=last_fail, cells=cells,
                              wall_seconds=time.time() - t0), indent=1))
    elif what == "cover":
        lo, hi, w, wmin = (Fraction(x) for x in sys.argv[2:6])
        queue, x = [], lo
        while x < hi:
            queue.append((x, min(x + w, hi)))
            x += w
        good, bad, cells = [], [], []
        t0 = time.time()
        while queue:
            l, h = queue.pop(0)
            try:
                r = cell(l, h)
                ok = r["homogeneous_reference"]["holds"]
            except AssertionError as exc:
                r, ok = {"cell": [str(l), str(h)], "error": str(exc)}, False
            print(json.dumps(dict(cell=[str(l), str(h)], holds=ok,
                                  ratio=r.get("homogeneous_reference", {}).get("ratio_lower"))), file=sys.stderr, flush=True)
            if ok:
                good.append((l, h))
                cells.append(dict(cell=r["cell"], ratio_lower=r["homogeneous_reference"]["ratio_lower"],
                                  lhs_lower=r["homogeneous_reference"]["lhs_lower"], rhs_upper=r["homogeneous_reference"]["rhs_upper"],
                                  s2d_upper=r["background"]["s2d_upper"], Delta_upper=r["Delta_upper"],
                                  D0r_upper=r["background"]["D0r_upper"], D1_upper=r["background"]["D1_upper"],
                                  min_abs_U_theta_c_over_eps_lower=r["background"]["min_abs_U_theta_c_over_eps_lower"],
                                  flat_17_holds=r["flat_reference_17"]["holds"],
                                  flat_17_ratio_lower=r["flat_reference_17"].get("ratio_lower")))
            elif h - l > wmin:
                m = (l + h) / 2
                queue[0:0] = [(l, m), (m, h)]
            else:
                bad.append((l, h))
        good.sort()
        merged = []
        for l, h in good:
            if merged and merged[-1][1] == l:
                merged[-1] = (merged[-1][0], h)
            else:
                merged.append((l, h))
        print(json.dumps(dict(meta=meta, cover=dict(lo=str(lo), hi=str(hi), width=str(w), min_width=str(wmin)),
                              certified_intervals=[[str(l), str(h), float(l), float(h)] for l, h in merged],
                              uncertified=[[str(l), str(h)] for l, h in sorted(bad)], cells=cells,
                              wall_seconds=time.time() - t0), indent=1))
    else:
        raise SystemExit(__doc__)
