"""Homogeneous-reference variant with a sharper remainder bound (route 2, wave 3, cross-check of the referee's gap cells).

Same inequality as cert_homog.py (DERIVATION_homogeneous_reference.md sections 2-6), but the background enters through
the sup-norm characteristic bootstrap re-derived in section 9 of that note, instead of route 1's additive bound
s_2d <= s0 + 2 eps r*/m_L:
    P = P_h + eps p1 cos th + u,  Q = eps q1 sin th + w,  q1 = cos(t-2),
    u_tt + u_t/t - u_thth = e^{2P}(Q_t^2 - Q_th^2),   w_tt - w_thth = -2(eps p1' cos th + u_t) Q_t + 2 P_th Q_th,
    sup_th(|u_t| + |u_th|) <= eps^2 Mu(t),  sup_th(|w_t| + |w_th|) <= eps^2 Mw(t)   (bootstrap, all eps in (0, eps_max]).
s_2d is then enclosed directly from the perturbed terminal tangent on theta-boxes (no additive remainder term), and
D1, D0r per t-tile. Delta and B are those of cert_homog.py.

Usage: python -B cert_homog_tight.py d1:d2 [d1:d2 ...] > out.json     (rational endpoints)
"""
import json
import math
import platform
import sys
import time
from fractions import Fraction

import mpmath

import cert_homog as CH
from cert_homog import Mode, delta_bound, iv, ivq, up, down

EPS = CH.EPS_MAX
A = CH.A_FR
NT = 400


def tiles_on(c2):
    """t-tiles [2 + j h, 2 + (j+1) h] covering [2, c2] with h = (c2 - 2)/NT (rational)."""
    d2 = c2 - A
    h = d2 / NT
    jmax = int((d2 + 2 * CH.H) // CH.H) + 1
    m = Mode(1, 1, 0, jmax)                       # p1, p1'
    out = []
    for j in range(NT):
        x1, x2 = j * h, (j + 1) * h
        X = iv.mpf([ivq(x1).a, ivq(x2).b])
        # Mode.at needs the tile inside one Taylor step: split the tile at a grid point if it straddles one
        J1, J2 = int(x1 // CH.H), int(x2 // CH.H)
        if J1 == J2 or x2 == J2 * CH.H:
            p, dp = m.at(X)
        else:
            g = J2 * CH.H
            pa, dpa = m.at(iv.mpf([ivq(x1).a, ivq(g).b]))
            pb, dpb = m.at(iv.mpf([ivq(g).a, ivq(x2).b]))
            p, dp = iv.mpf([min(pa.a, pb.a), max(pa.b, pb.b)]), iv.mpf([min(dpa.a, dpb.a), max(dpa.b, dpb.b)])
        T = ivq(A) + X
        q, dq = iv.cos(X), -iv.sin(X)
        PH = ivq(Fraction(1, 5)) - iv.log(T / 2) / 2
        mq = iv.mpf(max(abs(q).b, abs(dq).b))
        mp_ = iv.mpf(max(abs(p).b, abs(dp).b))
        out.append(dict(X=X, T=T, p=p, dp=dp, q=q, dq=dq, PH=PH, mq=mq, mp=mp_, w=ivq(h)))
    return out


def bootstrap(tiles, em):
    def integrals(Bu, Bw):
        gu, gw = [], []
        for t in tiles:
            Pmax = t["PH"] + em * abs(t["p"]) + Bu * em ** 2 * t["X"]
            gu.append(iv.mpf((iv.exp(2 * Pmax) * (t["mq"] + Bw * em) ** 2).b) * t["w"])
            gw.append(iv.mpf((abs(t["dp"] * t["dq"] + t["p"] * t["q"]) + 2 * em * (t["mp"] * Bw + t["mq"] * Bu)
                              + 2 * Bu * Bw * em ** 2).b) * t["w"])
        return gu, gw
    gu0, gw0 = integrals(iv.mpf(0), iv.mpf(0))
    Bu = iv.mpf(up(sum(gu0, iv.mpf(0)) * iv.mpf("1.02") + iv.mpf("0.01")))
    Bw = iv.mpf(up(sum(gw0, iv.mpf(0)) * iv.mpf("1.02") + iv.mpf("0.01")))
    gu, gw = integrals(Bu, Bw)
    Iu, Iw = sum(gu, iv.mpf(0)), sum(gw, iv.mpf(0))
    assert Iu.b < Bu.a and Iw.b < Bw.a, "bootstrap does not close"
    Mu, Mw, su, sw = [], [], iv.mpf(0), iv.mpf(0)
    for a_, b_ in zip(gu, gw):
        su, sw = su + a_, sw + b_
        Mu.append(iv.mpf(su.b))
        Mw.append(iv.mpf(sw.b))
    return dict(B_u=Bu, B_w=Bw, I_u=Iu, I_w=Iw, Mu=Mu, Mw=Mw)


def slab_D(tiles, bs, em):
    D1, D0r = iv.mpf(0), iv.mpf(0)
    pm = iv.mpf([-1, 1])
    for j, t in enumerate(tiles):
        Mu, Mw = bs["Mu"][j], bs["Mw"][j]
        T = t["T"]
        Pmax = t["PH"] + em * abs(t["p"]) + bs["B_u"] * em ** 2 * t["X"]
        eP = iv.exp(iv.mpf(Pmax.b))
        om = eP * (em * t["mq"] + em ** 2 * Mw)
        D1 = iv.mpf(max(D1.b, (2 * om).b))
        dV = pm * (T * (em * abs(t["dp"]) + em ** 2 * Mu)).b
        W = pm * (T * (em * abs(t["p"]) + em ** 2 * Mu)).b
        X = pm * (T * eP * (em * abs(t["dq"]) + em ** 2 * Mw)).b
        Y = pm * (T * eP * (em * abs(t["q"]) + em ** 2 * Mw)).b
        V = iv.mpf(1) / 2 + dV
        sigma = X * (1 - V) + W * Y
        S11 = -2 * X ** 2 + 2 * Y ** 2
        S22 = -(X ** 2 - Y ** 2) - (dV + dV ** 2) + W ** 2
        S12 = V * X - W * Y
        normS = abs(S11 + S22) / 2 + iv.sqrt(((S11 - S22) / 2) ** 2 + S12 ** 2)
        D0r = iv.mpf(max(D0r.b, ((abs(sigma) + normS) / T ** 2).b))
    return D1, D0r


def tangent(ph, qh, PHc, X, epsv, ru, rw, Bu_d):
    """U_th(c, th)/eps on a theta-box X: (-p1 sin th + eps r1, e^P (q1 cos th + eps r2))."""
    E = iv.exp(PHc + epsv * ph * iv.cos(X) + iv.mpf([-1, 1]) * Bu_d)
    return -ph * iv.sin(X) + epsv * ru, E * (qh * iv.cos(X) + epsv * rw)


def lhs_cell(dlo, dhi, bs, em, target, nsub=10, n0=512, min_w=2.0 ** -16, max_eval=60000):
    """min over th and d in [dlo, dhi] of sqrt((1-|cos|)/2) for the perturbed tangent; None if a box fails."""
    jmax = int((dhi + 2 * CH.H) // CH.H) + 1
    m = Mode(1, 1, 0, jmax)
    epsv = iv.mpf([0, em.b])
    pm = iv.mpf([-1, 1])
    worst, evals, minU = mpmath.inf, 0, mpmath.inf
    TWO_PI = 2 * iv.pi
    for s in range(nsub):
        a1 = dlo + (dhi - dlo) * Fraction(s, nsub)
        a2 = dlo + (dhi - dlo) * Fraction(s + 1, nsub)
        D = iv.mpf([ivq(a1).a, ivq(a2).b])
        p_c, _ = m.at(D)
        q_c = iv.cos(D)
        C = ivq(A) + D
        PHc = ivq(Fraction(1, 5)) - iv.log(C / 2) / 2
        ru, rw = pm * bs["B_u"], pm * bs["B_w"]
        Bu_d = em ** 2 * bs["B_u"] * D
        boxes = [iv.mpf([(TWO_PI * k / n0).a, (TWO_PI * (k + 1) / n0).b]) for k in range(n0)]
        while boxes:
            new = []
            for Xb in boxes:
                u1, u2 = tangent(p_c, q_c, PHc, Xb, epsv, ru, rw, Bu_d)
                v1, v2 = tangent(p_c, q_c, PHc, Xb + 2 * D, epsv, ru, rw, Bu_d)
                N = u1 * v2 - u2 * v1
                Dd = u1 * v1 + u2 * v2
                U2, V2 = u1 ** 2 + u2 ** 2, v1 ** 2 + v2 ** 2
                evals += 1
                lo2 = _lhs_sq_lower(N, Dd, U2, V2)
                lo = mpmath.sqrt(lo2) if (lo2 is not None and lo2 > 0) else mpmath.mpf(0)
                minU = min(minU, U2.a)
                if lo > target:
                    worst = min(worst, lo)
                elif (Xb.b - Xb.a) < min_w or evals > max_eval:
                    return None, dict(evaluations=evals, fail_sub=[str(a1), str(a2)], fail_box=[float(Xb.a), float(Xb.b)],
                                      lhs_lower=float(lo), target=float(target))
                else:
                    mid = Xb.mid
                    new += [iv.mpf([Xb.a, mid]), iv.mpf([mid, Xb.b])]
            boxes = new
    return worst, dict(evaluations=evals, min_abs_U_over_eps_lower=float(mpmath.sqrt(minU)) if minU > 0 else 0.0)


def _lhs_sq_lower(N, D, U2, V2):
    P2 = U2 * V2
    if P2.a <= 0:
        return None
    P = iv.sqrt(P2)
    s2lo = (N ** 2).a if not (N.a <= 0 <= N.b) else mpmath.mpf(0)
    cabs = min(abs(D).b / P.a, mpmath.mpf(1))
    return (iv.mpf(s2lo) / (iv.mpf(P2.b) * 2 * (1 + iv.mpf(cabs)))).a


def cell_tight(d1, d2):
    t0 = time.time()
    em = ivq(EPS)
    tiles = tiles_on(A + d2)
    bs = bootstrap(tiles, em)
    D1, D0r = slab_D(tiles, bs, em)
    B = iv.exp(iv.mpf(max(1.0, float(up(ivq(CH.MU) * (ivq(d2) / ivq(A)) ** 2)))) / 2)
    Delta, dinfo = delta_bound(d1, d2, B)
    D2i = ivq(d2)
    rhs = B * (iv.exp(B * D2i * (D1 + D2i * D0r)) - 1)
    target = iv.mpf(Delta) + rhs
    lhs, info = lhs_cell(d1, d2, bs, em, target.b)
    out = dict(cell=[str(d1), str(d2)], bootstrap=dict(B_u=float(bs["B_u"].b), B_w=float(bs["B_w"].b),
                                                        I_u=float(bs["I_u"].b), I_w=float(bs["I_w"].b)),
               D1_upper=float(D1.b), D0r_upper=float(D0r.b), B=float(B.b), Delta_upper=float(Delta),
               Delta_k=dinfo["k_at_max"], rhs_upper=float(rhs.b), lhs_info=info)
    if lhs is not None:
        lhs_new = iv.mpf(lhs) - iv.mpf(Delta)
        out.update(free_lhs_lower=float(lhs), lhs_lower=float(lhs_new.a), ratio_lower=float((lhs_new / rhs).a),
                   holds=bool(lhs_new.a > rhs.b))
    else:
        out.update(holds=False)
    out["wall_seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    meta = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, eps_set=f"(0, {EPS}]", NT=NT,
                method="sup-norm characteristic bootstrap (DERIVATION_homogeneous_reference.md section 9)")
    cells = []
    for spec in sys.argv[1:]:
        lo, hi = (Fraction(x) for x in spec.split(":"))
        r = cell_tight(lo, hi)
        print(json.dumps(dict(cell=r["cell"], holds=r["holds"], ratio=r.get("ratio_lower"), sec=round(r["wall_seconds"], 1))),
              file=sys.stderr, flush=True)
        cells.append(r)
    print(json.dumps(dict(meta=meta, cells=cells), indent=1))
