"""Angle-form s_2d bound for the homogeneous-reference variant (route 2, cross-check of the referee's gap edges).

Re-derivation (DERIVATION_homogeneous_reference.md section 10):
  V = U_th(c, th)/eps = V0 + dV,  V0 = (-A sin th, B cos th),  A = p1(c),  B = e^{P_h(c)} cos d.
  (i)   V0(th) x V0(th + 2d) = A B sin 2d for every th, so the angle D0 between V0(th) and V0(th+2d) has
        |sin D0| = |A B sin 2d| / (|V0(th)| |V0(th+2d)|), and dist(D0, pi Z) = asin|sin D0| =: delta0 in [0, pi/2].
  (ii)  |dV| <= rho with rho = sqrt(al^2 + be^2), al = eps M_u(c), be = e^{P_h(c)}((e^{eps|A| + U} - 1)|cos d| + e^{eps|A|+U} eps M_w(c)),
        U = eps^2 M_u(c) (c - 2) (sup-norm bootstrap, section 9). The angle between V and V0 is <= asin(rho/|V0|) if rho < |V0|.
  (iii) dist(., pi Z) is 1-Lipschitz, so dist(D, pi Z) >= delta0 - eta, eta = asin(rho/|V0(th)|) + asin(rho/|V0(th+2d)|),
        and (1 - |cos D|)/2 = sin^2(dist/2) >= sin^2((delta0 - eta)/2) when delta0 > eta.
  Evaluated without inverse trig: sin(delta0 - eta) >= |sinD0| cos(eta) - |cosD0| sin(eta), sin(eta) <= a1 + a2,
  cos(eta) >= sqrt(1-a1^2) sqrt(1-a2^2) - a1 a2 (a_i = rho/|V0_i|), cos(delta0 - eta) <= |cosD0| + sin(eta),
  and sin^2(x/2) = sin^2 x / (2 (1 + cos x)).
D0r uses the exact 2x2 norm ||S' + sigma J|| = sqrt(E^2 + sigma^2) + sqrt(F^2 + S12^2) (E, F = half sum, half difference
of the diagonal), D1 and the bootstrap as in cert_homog_tight.py, Delta and B as in cert_homog.py.

Usage: python -B cert_homog_angle.py nsub d1:d2 [d1:d2 ...] > out.json     (rational endpoints)
"""
import json
import platform
import sys
import time
from fractions import Fraction

import mpmath

import cert_homog as CH
import cert_homog_tight as CT
from cert_homog import Mode, delta_bound, iv, ivq, up

EPS = CH.EPS_MAX
A = CH.A_FR


def slab_D_exact(tiles, bs, em):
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
        E, F = (S11 + S22) / 2, (S11 - S22) / 2
        nrm = iv.sqrt(E ** 2 + sigma ** 2) + iv.sqrt(F ** 2 + S12 ** 2)
        D0r = iv.mpf(max(D0r.b, (nrm / T ** 2).b))
    return D1, D0r


def lhs_angle(dlo, dhi, bs, em, target, nsub=8, n0=256, min_w=2.0 ** -18, max_eval=400000):
    jmax = int((dhi + 2 * CH.H) // CH.H) + 1
    m = Mode(1, 1, 0, jmax)
    TWO_PI = 2 * iv.pi
    Mu_c, Mw_c = bs["Mu"][-1], bs["Mw"][-1]
    worst, evals, minV0 = mpmath.inf, 0, mpmath.inf
    rho_max = iv.mpf(0)
    for s in range(nsub):
        a1 = dlo + (dhi - dlo) * Fraction(s, nsub)
        a2 = dlo + (dhi - dlo) * Fraction(s + 1, nsub)
        D = iv.mpf([ivq(a1).a, ivq(a2).b])
        Ac, _ = m.at(D)
        C = ivq(A) + D
        PHc = ivq(Fraction(1, 5)) - iv.log(C / 2) / 2
        Bc = iv.exp(PHc) * iv.cos(D)
        U = em ** 2 * Mu_c * D
        x = em * abs(Ac) + U
        al = em * Mu_c
        be = iv.exp(PHc) * ((iv.exp(x) - 1) * abs(iv.cos(D)) + iv.exp(x) * em * Mw_c)
        rho = iv.mpf(iv.sqrt(al ** 2 + be ** 2).b)
        rho_max = iv.mpf(max(rho_max.b, rho.b))
        S2, C2 = iv.sin(2 * D), iv.cos(2 * D)
        Ssum, Sdif = (Ac ** 2 + Bc ** 2) / 2, (Bc ** 2 - Ac ** 2) / 2
        N0 = abs(Ac * Bc * S2)
        boxes = [iv.mpf([(TWO_PI * k / n0).a, (TWO_PI * (k + 1) / n0).b]) for k in range(n0)]
        while boxes:
            new = []
            for X in boxes:
                evals += 1
                U2 = Ssum + Sdif * iv.cos(2 * X)
                Up2 = Ssum + Sdif * iv.cos(2 * X + 4 * D)
                Dd = Ssum * C2 + Sdif * iv.cos(2 * X + 2 * D)
                ok_box, lo = False, mpmath.mpf(0)
                if U2.a > 0 and Up2.a > 0:
                    n1, n2 = iv.sqrt(U2), iv.sqrt(Up2)
                    minV0 = min(minV0, n1.a)
                    a1v, a2v = rho / n1.a, rho / n2.a
                    if a1v.b < 1 and a2v.b < 1:
                        sinD0 = iv.mpf((N0 / (n1 * n2)).a)
                        cosD0 = iv.mpf(min(mpmath.mpf(1), (abs(Dd) / (iv.mpf(n1.a) * iv.mpf(n2.a))).b))
                        sin_eta = iv.mpf((a1v + a2v).b)
                        cos_eta = iv.mpf((iv.sqrt(1 - a1v ** 2) * iv.sqrt(1 - a2v ** 2) - a1v * a2v).a)
                        sx = (sinD0 * cos_eta - cosD0 * sin_eta).a
                        if sx > 0:
                            cx = min(mpmath.mpf(1), (cosD0 + sin_eta).b)
                            lo = mpmath.sqrt((iv.mpf(sx) ** 2 / (2 * (1 + iv.mpf(cx)))).a)
                            ok_box = lo > target
                if ok_box:
                    worst = min(worst, lo)
                elif (X.b - X.a) < min_w or evals > max_eval:
                    return None, dict(evaluations=evals, fail_sub=[str(a1), str(a2)], fail_box=[float(X.a), float(X.b)],
                                      lhs_lower=float(lo), target=float(target), rho=float(rho.b))
                else:
                    mid = X.mid
                    new += [iv.mpf([X.a, mid]), iv.mpf([mid, X.b])]
            boxes = new
    return worst, dict(evaluations=evals, min_V0_lower=float(minV0), rho_max=float(rho_max.b),
                       min_U_over_eps_lower=float((iv.mpf(minV0) - rho_max).a))


def cell_angle(d1, d2, nsub):
    t0 = time.time()
    em = ivq(EPS)
    tiles = CT.tiles_on(A + d2)
    bs = CT.bootstrap(tiles, em)
    D1, D0r = slab_D_exact(tiles, bs, em)
    B = iv.exp(iv.mpf(max(1.0, float(up(ivq(CH.MU) * (ivq(d2) / ivq(A)) ** 2)))) / 2)
    Delta, dinfo = delta_bound(d1, d2, B)
    D2i = ivq(d2)
    rhs = B * (iv.exp(B * D2i * (D1 + D2i * D0r)) - 1)
    target = (iv.mpf(Delta) + rhs).b
    lhs, info = lhs_angle(d1, d2, bs, em, target, nsub=nsub)
    out = dict(cell=[str(d1), str(d2)], d=[float(d1), float(d2)],
               bootstrap=dict(B_u=float(bs["B_u"].b), B_w=float(bs["B_w"].b), Mu_c=float(bs["Mu"][-1].b), Mw_c=float(bs["Mw"][-1].b)),
               D1_upper=float(D1.b), D0r_upper=float(D0r.b), B=float(B.b), Delta_upper=float(Delta), Delta_k=dinfo["k_at_max"],
               rhs_upper=float(rhs.b), lhs_info=info)
    if lhs is not None:
        lhs_new = iv.mpf(lhs) - iv.mpf(Delta)
        out.update(free_lhs_lower=float(lhs), s2d_upper_equiv=float(1 - 2 * lhs ** 2), lhs_lower=float(lhs_new.a),
                   ratio_lower=float((lhs_new / rhs).a), holds=bool(lhs_new.a > rhs.b))
    else:
        out.update(holds=False)
    out["wall_seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    nsub = int(sys.argv[1])
    meta = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, eps_set=f"(0, {EPS}]", nsub=nsub,
                method="angle-form s_2d (section 10), sup-norm bootstrap (section 9), exact 2x2 D0r")
    cells = []
    for spec in sys.argv[2:]:
        lo, hi = (Fraction(x) for x in spec.split(":"))
        r = cell_angle(lo, hi, nsub)
        print(json.dumps(dict(cell=r["cell"], holds=r["holds"], ratio=r.get("ratio_lower"), sec=round(r["wall_seconds"], 1))),
              file=sys.stderr, flush=True)
        cells.append(r)
    print(json.dumps(dict(meta=meta, cells=cells), indent=1))
