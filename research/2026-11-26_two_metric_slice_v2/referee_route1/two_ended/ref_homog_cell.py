#!/usr/bin/env python3
"""Referee certificate of route 2's homogeneous-reference variant on one delay cell (route 1 background).

Background: K=1, v*=1/2, a=2, P_h(a)=1/5; data P = 1/5 + eps cos th, Q = eps sin th, P_t = -1/4, Q_t = 0; eps in (0, eps_max].
Decomposition as in ref_background_certificate.py (P = P_h + eps p1 cos th + u, Q = eps q1 sin th + w, q1 = cos(t-2)), but p1
is now carried past the radius of its Taylor series at t=2 by validated Taylor steps of the Bessel-0 equation
t y'' + y' + k^2 t y = 0 (exact rational expansion points, interval data, majorant tail with ratio 1/2).
Remainder: sup-norm Riemann-invariant bootstrap (same lemma as before), on [2, c2].

Variant inequality (route 2, section 5):  sqrt((1 - s_2d)/2) - Delta  >  B (exp(B d (D1 + d D0r)) - 1),  B = e^{1/2},
  D1 = 2 sup|omega|,  D0r = sup ||M0 - diag(1/4,0)/t^2||  (Frobenius bound, entries from the exact M0 formula),
  Delta = sup_k q_k |S_1k - S_flk| = sup_k q_k |w_1k(c) - w_flk(c)|, with w_1k = sqrt(t/a) y_k, y_k(a) = 0, y_k'(a) = 1.
Delta: k = 0 in closed form, 1 <= k <= K0 by validated stepping at the cell midpoint plus a mean-value pad,
k > K0 by the tail bound k|e_k(c)| <= mu B_k (1/a - 1/c)/k with B_k = exp(mu (1/a - 1/c)/(2k)) (energy lemma with q_k = k).
"""
import json
import sys
import time
from fractions import Fraction as Fr

from mpmath import iv, mp, mpf

mp.dps = 34
iv.dps = 34


def I(x):
    if isinstance(x, Fr):
        return iv.mpf(x.numerator) / iv.mpf(x.denominator)
    return iv.mpf(x)


def lo(x):
    return mpf(x.a)


def hi(x):
    return mpf(x.b)


def up(x):
    return iv.mpf(hi(x))


def sym(r):
    rr = hi(r) if hasattr(r, 'b') else mpf(r)
    return iv.mpf([-rr, rr])


def imax(x, y):
    return iv.mpf([max(lo(x), lo(y)), max(hi(x), hi(y))])


A0 = Fr(2)
MU = Fr(1, 4)
NTAY = 60


def series(b, y0, y1, k, N=NTAY):
    """Interval Taylor coefficients c_0..c_{N+1} of t y'' + y' + k^2 t y = 0 about t = b."""
    bI = I(b)
    k2 = k * k
    c = [y0, y1]
    for m in range(0, N):
        cm1 = c[m - 1] if m >= 1 else I(0)
        c.append(-((m + 1) ** 2 * c[m + 1] + k2 * bI * c[m] + k2 * cm1) / (bI * (m + 2) * (m + 1)))
    return c


def tails(b, h, k, c, N=NTAY, x=Fr(1, 4)):
    """Majorant |c_m| <= M r^{-m} (r = h/x) for all m, by induction from m <= N+1; tails for |s| <= h."""
    r = h / x
    rI, bI, xI = I(r), I(b), I(x)
    f = rI / bI + k * k * rI ** 2 * (1 + rI / bI) / ((N + 1) * (N + 2))
    assert hi(f) < 1, (b, h, k)
    M = I(0)
    for m in range(N + 2):
        M = imax(M, up(abs(c[m]) * rI ** m))
    tv = up(M * xI ** (N + 2) / (1 - xI))
    td = up(M / rI * xI ** (N + 1) * ((N + 2) - (N + 1) * xI) / (1 - xI) ** 2)
    return tv, td


def eval_series(c, s, tv, td):
    n = len(c) - 1
    v = c[n]
    for m in range(n - 1, -1, -1):
        v = v * s + c[m]
    dv = c[n] * n
    for m in range(n - 1, 0, -1):
        dv = dv * s + c[m] * m
    return v + sym(tv), dv + sym(td)


def step_matrix(b, h, k):
    """2x2 interval transfer (y, y')(b) -> (y, y')(b+h), from exact basis data (thin intervals, no wrapping)."""
    cols = []
    for y0, y1 in ((I(1), I(0)), (I(0), I(1))):
        c = series(b, y0, y1, k)
        tv, td = tails(b, h, k, c)
        cols.append(eval_series(c, I(h), tv, td))
    return [[cols[0][0], cols[1][0]], [cols[0][1], cols[1][1]]]


def propagate(k, y0, y1, t0, t1, hmax):
    """Data at each step start and at t1, by products of thin step matrices."""
    out = []
    b = t0
    while b < t1:
        h = min(hmax, t1 - b, b / 8)
        out.append((b, h, y0, y1))
        T = step_matrix(b, h, k)
        y0, y1 = T[0][0] * y0 + T[0][1] * y1, T[1][0] * y0 + T[1][1] * y1
        b = b + h
    return out, (y0, y1)


class P1:
    """p1 on [2, t_end]: p1'' + p1'/t + p1 = 0, p1(2) = 1, p1'(2) = 0 (k = 1)."""

    def __init__(self, t_end, hstep=Fr(1, 8)):
        segs, _ = propagate(1, I(1), I(0), A0, t_end, hstep)
        self.steps = []
        for b, h, y0, y1 in segs:
            c = series(b, y0, y1, 1)
            tv, td = tails(b, h, 1, c)
            self.steps.append((b, h, c, tv, td))

    def on(self, tlo, thi):
        for b, h, c, tv, td in self.steps:
            if b <= tlo and thi <= b + h:
                s = iv.mpf([lo(I(tlo - b)), hi(I(thi - b))])
                return eval_series(c, s, tv, td)
        raise ValueError('interval straddles a step boundary')


def w1_at(k, c):
    """w_1k(c) = sqrt(c/a) y_k(c), y_k(a) = 0, y_k'(a) = 1."""
    hmax = min(Fr(1, 4), Fr(2, k))
    _, (y, dy) = propagate(k, I(0), I(1), A0, c, hmax)
    return iv.sqrt(I(c) / I(A0)) * y


def run(d1, d2, eps_max, nsub=10, nth=4096, K0=16, tile=Fr(1, 64)):
    t0 = time.time()
    E = I(eps_max)
    c1, c2 = A0 + d1, A0 + d2
    pp = P1(c2 + Fr(1, 8))
    # ---- t tiles on [2, c2]: multiples of 1/64 (step boundaries are multiples of 1/8), plus c2
    edges = []
    j = 0
    while A0 + tile * j < c2:
        edges.append(A0 + tile * j)
        j += 1
    edges.append(c2)
    tiles = []
    for j in range(len(edges) - 1):
        tlo, thi = edges[j], edges[j + 1]
        T = iv.mpf([lo(I(tlo)), hi(I(thi))])
        X = T - 2
        p, dp = pp.on(tlo, thi)
        q, dq = iv.cos(X), -iv.sin(X)
        tiles.append(dict(T=T, X=X, W=up(I(thi) - I(tlo)), p=p, dp=dp, q=q, dq=dq,
                          mq=imax(abs(q), abs(dq)), mp=imax(abs(p), abs(dp)),
                          PH=I(Fr(1, 5)) - iv.log(T / 2) / 2))

    def integrals(Bu, Bw):
        Bu, Bw = I(Bu), I(Bw)
        gu, gw = [], []
        for tl in tiles:
            g1 = iv.exp(2 * (tl['PH'] + E * abs(tl['p']) + Bu * E ** 2 * up(tl['X']))) * (tl['mq'] + Bw * E) ** 2
            g2 = abs(tl['dp'] * tl['dq'] + tl['p'] * tl['q']) + 2 * E * (tl['mp'] * Bw + tl['mq'] * Bu) + 2 * Bu * Bw * E ** 2
            gu.append(up(g1) * tl['W'])
            gw.append(up(g2) * tl['W'])
        return gu, gw

    gu0, gw0 = integrals(0, 0)
    Bu = hi(sum(gu0, I(0))) * mpf('1.03') + mpf('0.02')
    Bw = hi(sum(gw0, I(0))) * mpf('1.03') + mpf('0.02')
    gu, gw = integrals(Bu, Bw)
    Iu, Iw = sum(gu, I(0)), sum(gw, I(0))
    assert hi(Iu) < Bu and hi(Iw) < Bw
    Mu, Mw = [], []
    su, sw = I(0), I(0)
    for j in range(len(tiles)):
        su, sw = up(su + gu[j]), up(sw + gw[j])
        Mu.append(su)
        Mw.append(sw)
    # ---- D1 and D0r over the slab (theta-uniform bounds per t tile)
    D1e = I(0)
    D0r = I(0)
    for j, tl in enumerate(tiles):
        U0 = E ** 2 * Mu[j] * up(tl['X'])
        eP = iv.exp(up(tl['PH'] + E * abs(tl['p']) + U0))
        D1e = imax(D1e, up(2 * eP * (tl['mq'] + E * Mw[j])))
        eta = E * abs(tl['dp']) + E ** 2 * Mu[j]
        bet = eP * (E * abs(tl['dq']) + E ** 2 * Mw[j])
        dlt = eP * (E * abs(tl['q']) + E ** 2 * Mw[j])
        gam = E * abs(tl['p']) + E ** 2 * Mu[j]
        tmin = iv.mpf(lo(tl['T']))
        r11 = 2 * imax(bet ** 2, dlt ** 2)
        r12 = 2 * bet * eta + 2 * gam * dlt
        r21 = bet / tmin
        r22 = eta / tmin + eta ** 2 + bet ** 2 + dlt ** 2 + gam ** 2
        D0r = imax(D0r, up(iv.sqrt(r11 ** 2 + r12 ** 2 + r21 ** 2 + r22 ** 2)))
    D1 = up(D1e * E)
    # ---- Delta over the cell
    D1I, D2I = I(d1), I(d2)
    dmid = (d1 + d2) / 2
    cmid = A0 + dmid
    hcell = d2 - d1
    inv = 1 / I(A0) - 1 / I(c2)                      # (1/a - 1/c) <= this on the cell
    delta_terms = {}
    # k = 0: q_0 |e_0| = |d - sqrt(a c) log(c/a)| / d, over the cell (interval in d)
    # f(d) = d - sqrt(a(a+d)) log(1+d/a) > 0 and f' = 1 - sqrt(a/(a+d))(1 + log(1+d/a)/2) > 0 on the cell (both certified),
    # so q_0|e_0| = f(d)/d <= f(d2)/d1.
    Dc = iv.mpf([lo(D1I), hi(D2I)])
    fprime = 1 - iv.sqrt(I(A0) / (I(A0) + Dc)) * (1 + iv.log((I(A0) + Dc) / I(A0)) / 2)
    f_lo = D1I - iv.sqrt(I(A0) * (I(A0) + D1I)) * iv.log((I(A0) + D1I) / I(A0))
    assert lo(fprime) > 0 and lo(f_lo) > 0
    f_d2 = D2I - iv.sqrt(I(A0) * (I(A0) + D2I)) * iv.log((I(A0) + D2I) / I(A0))
    delta_terms[0] = hi(f_d2 / D1I)
    for k in range(1, K0 + 1):
        Bk = iv.exp(I(MU) * inv / (2 * k))
        w1 = w1_at(k, cmid)
        ek = abs(w1 - iv.sin(k * I(dmid)) / k) * k
        pad = I(hcell) / 2 * I(MU) * Bk * inv
        delta_terms[k] = hi(ek + pad)
    Btail = iv.exp(I(MU) * inv / (2 * (K0 + 1)))
    tail = up(I(MU) * Btail * inv / (K0 + 1))
    Delta = max(max(delta_terms.values()), hi(tail))
    kmax = max(delta_terms, key=lambda kk: delta_terms[kk])
    # ---- terminal slice: s_2d and min|U_th(c)| per sub-cell
    jl = len(tiles) - 1
    Muc, Mwc = Mu[jl], Mw[jl]
    EPS = iv.mpf([0, hi(E)])
    alpha = sym(E * Muc)          # |u_th| / eps
    beta = sym(E * Mwc)           # |w_th| / eps
    UU = sym(E ** 2 * Muc * (I(c2) - 2))
    B = iv.exp(I(Fr(1, 2)))
    RHS = B * (iv.exp(B * D2I * (D1 + D2I * D0r)) - 1)
    subs = []
    PI = iv.pi
    for i in range(nsub):
        sd1 = d1 + (d2 - d1) * i / nsub
        sd2 = d1 + (d2 - d1) * (i + 1) / nsub
        Dsub = iv.mpf([lo(I(sd1)), hi(I(sd2))])
        pc, dpc = pp.on(A0 + sd1, A0 + sd2)
        qc = iv.cos(Dsub)
        ePHc = iv.exp(I(Fr(1, 5)) - iv.log((2 + Dsub) / 2) / 2)
        smax = mpf(0)
        vmin = None
        for j in range(nth):
            th = iv.mpf([lo(2 * PI * j / nth), hi(2 * PI * (j + 1) / nth)])
            th2 = th + 2 * Dsub
            s1, c1_ = iv.sin(th), iv.cos(th)
            s2, c2_ = iv.sin(th2), iv.cos(th2)
            V1 = -pc * s1 + alpha
            V2 = ePHc * iv.exp(EPS * pc * c1_ + UU) * (qc * c1_ + beta)
            W1 = -pc * s2 + alpha
            W2 = ePHc * iv.exp(EPS * pc * c2_ + UU) * (qc * c2_ + beta)
            nV = iv.sqrt(V1 ** 2 + V2 ** 2)
            nW = iv.sqrt(W1 ** 2 + W2 ** 2)
            assert lo(nV) > 0 and lo(nW) > 0
            val = hi(abs(V1 * W1 + V2 * W2) / (iv.mpf(lo(nV)) * iv.mpf(lo(nW))))
            smax = max(smax, val)
            vmin = lo(nV) if vmin is None else min(vmin, lo(nV))
        S = iv.mpf(min(smax, mpf(1)))
        LHSf = iv.sqrt((1 - S) / 2)
        LHS = LHSf - iv.mpf(Delta)
        ratio = LHS / RHS
        subs.append(dict(d=[float(sd1), float(sd2)], s2d_upper=float(smax), free_lower=float(lo(LHSf)),
                         LHS_lower=float(lo(LHS)), ratio_lower=float(lo(ratio)), minUth_over_eps_lower=float(vmin)))
    out = dict(cell=[str(d1), str(d2)], eps_max=str(eps_max), nsub=nsub, nth=nth, K0=K0,
               bootstrap=dict(B_u=float(Bu), B_w=float(Bw), I_u=float(hi(Iu)), I_w=float(hi(Iw))),
               Mu_c_over_eps2=float(hi(Muc)), Mw_c_over_eps2=float(hi(Mwc)),
               D1_upper=float(hi(D1)), D0r_upper=float(hi(D0r)), B=float(hi(B)), RHS_upper=float(hi(RHS)),
               Delta_upper=float(Delta), Delta_argmax_k=kmax,
               Delta_terms={str(k): float(v) for k, v in delta_terms.items()}, Delta_tail=float(hi(tail)),
               subcells=subs, ratio_lower=min(s['ratio_lower'] for s in subs),
               s2d_upper_max=max(s['s2d_upper'] for s in subs), wall_s=round(time.time() - t0, 1))
    return out


if __name__ == '__main__':
    d1, d2 = Fr(sys.argv[1]), Fr(sys.argv[2])
    nsub = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    nth = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
    res = run(d1, d2, Fr(3, 10000), nsub=nsub, nth=nth)
    print(json.dumps(res, indent=1))
    if len(sys.argv) > 5:
        with open(sys.argv[5], 'w') as f:
            json.dump(res, f, indent=1)
