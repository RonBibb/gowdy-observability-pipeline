"""Two-ended reverse inequality for configuration D (both full metrics) on route 1's background (route 2, wave 4).

DERIVATION_two_ended.md. For every eps in (0, 3e-4] and every delay in the cell:
    kappa_D - Delta_tot  >  B (exp(B d (D1 + d D0r)) - 1),
    kappa_D^2 = (1/2) inf_th (a_+^2 + a_-^2),  a_+- = <n_c(th +- d), nu_a(th)>  (actual unit normal at c, tangent at a),
    Delta_tot = sqrt(Delta_S^2 + Delta_C^2): Bessel-0 against flat, position (weight q_k) and velocity (weight 1).
Perturbations: the direction of U_th(c) is within asin(rho/|V0|) of V0 = (-A sin x, B cos x) (sections 9-10 of
DERIVATION_homogeneous_reference.md); nu_a(th) ~ (-sin th, e^{1/5 + eps cos th} cos th) is within asin(rho_a/|nu0|) of
nu0 = (-sin th, e^{1/5} cos th), rho_a = e^{1/5}(e^{eps_max} - 1). Then |a| >= |a0| cos(eta) - sin(eta).

Usage: python -B cert_two_ended.py nsub d1:d2 [d1:d2 ...] > out.json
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
from cert_homog_angle import slab_D_exact, lhs_angle

EPS = CH.EPS_MAX
A = CH.A_FR
E5 = None


def delta_C_bound(d1, d2, B):
    """sup_k |C1_k - cos(k d)| over the cell, C1_k = z(c) for z'' + (k^2 + mu/t^2) z = 0, z(a) = 1, z'(a) = 0."""
    dm = (d1 + d2) / 2
    hcell = d2 - d1
    c1, cm = A + d1, A + dm
    jmax = int((d2 + 2 * CH.H) // CH.H) + 1
    mu = ivq(CH.MU)
    a_iv = ivq(A)
    D1i, D2i = ivq(d1), ivq(d2)
    mv = ivq(hcell) / 2 * mu * D2i * B / (a_iv * ivq(c1))
    terms = {}
    Dc = iv.mpf([D1i.a, D2i.b])
    Cc = a_iv + Dc
    e0 = iv.sqrt(Cc / a_iv) * (1 - iv.log(Cc / a_iv) / 2) - 1
    terms[0] = abs(e0).b
    y_a = 1 / iv.sqrt(a_iv)
    yp_a = -1 / (2 * a_iv * iv.sqrt(a_iv))
    for k in range(1, CH.KMAX + 1):
        m0, m1 = Mode(k, 1, 0, jmax), Mode(k, 0, 1, jmax)
        y0c, _ = m0.at(dm)
        y1c, _ = m1.at(dm)
        z1 = iv.sqrt(ivq(cm)) * (y_a * y0c + yp_a * y1c)
        terms[k] = (abs(z1 - iv.cos(k * ivq(dm))) + mv).b
    tail = (B * mu * D2i / (a_iv * ivq(c1) * (CH.KMAX + 1))).b
    kstar = max(terms, key=lambda k: terms[k])
    nz = max(max(v for k, v in terms.items() if k >= 1), tail)
    # zeta = |e_0| / (q_0 |S1_0|) with q_0 = 1/d, S1_0 = -sqrt(a c) log(c/a): the k = 0 velocity error is
    # controlled by the k = 0 position component of the test quantity itself (DERIVATION_two_ended.md section 7)
    S10 = iv.sqrt(a_iv * Cc) * iv.log(Cc / a_iv)
    zeta = (abs(e0) * Dc / S10).b
    return max(max(terms.values()), tail), {"k_at_max": kstar, "tail_upper": float(tail), "nonzero_k_max": float(nz),
                                             "e0_upper": float(terms[0]), "zeta_upper": float(zeta),
                                             "per_k_upper": {str(k): float(v) for k, v in list(terms.items())[:8]}}


def kappa_two_ended(dlo, dhi, bs, em, target, nsub=8, n0=256, min_w=2.0 ** -18, max_eval=400000):
    jmax = int((dhi + 2 * CH.H) // CH.H) + 1
    m = Mode(1, 1, 0, jmax)
    TWO_PI = 2 * iv.pi
    Mu_c, Mw_c = bs["Mu"][-1], bs["Mw"][-1]
    Ea = iv.exp(ivq(Fraction(1, 5)))
    rho_a = Ea * (iv.exp(em) - 1)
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
        Ssum, Sdif = (Ac ** 2 + Bc ** 2) / 2, (Bc ** 2 - Ac ** 2) / 2
        Pm, Pp = (Bc - Ac * Ea) / 2, (Bc + Ac * Ea) / 2
        sD = iv.sin(D)
        boxes = [iv.mpf([(TWO_PI * k / n0).a, (TWO_PI * (k + 1) / n0).b]) for k in range(n0)]
        while boxes:
            new = []
            for X in boxes:
                evals += 1
                nu2 = iv.sin(X) ** 2 + (Ea * iv.cos(X)) ** 2          # sum of squares (no cancellation)
                nun = iv.sqrt(nu2)
                eta_a = rho_a / nun.a
                lo2 = mpmath.mpf(0)
                ok = True
                for sign in (1, -1):
                    Xs = X + sign * D
                    V2 = (Ac * iv.sin(Xs)) ** 2 + (Bc * iv.cos(Xs)) ** 2   # sum of squares: no cancellation at small B_c
                    if V2.a <= 0:
                        ok = False
                        break
                    Vn = iv.sqrt(V2)
                    minV0 = min(minV0, Vn.a)
                    cross = Pm * iv.sin(2 * X + sign * D) - sign * Pp * sD
                    a0 = (abs(cross) / (Vn * nun)).a
                    s_eta = (rho / Vn.a + eta_a).b
                    if s_eta >= 1:
                        ok = False
                        break
                    c_eta = iv.sqrt(1 - iv.mpf(s_eta) ** 2).a
                    # |cos(phi0 +- eta)| >= |cos phi0| cos eta - |sin phi0| sin eta, |sin phi0| = sqrt(1 - a0^2);
                    # increasing in a0, so a0's lower bound is used in both terms (asin superadditivity gives eta <= pi/2)
                    a0i = iv.mpf(min(a0, mpmath.mpf(1)))
                    alow = a0i * c_eta - iv.sqrt(1 - a0i ** 2) * s_eta
                    if alow.a > 0:
                        lo2 += (alow ** 2).a
                if ok:
                    kap = mpmath.sqrt(lo2 / 2)
                    ok = kap > target
                else:
                    kap = mpmath.mpf(0)
                if ok:
                    worst = min(worst, kap)
                elif (X.b - X.a) < min_w or evals > max_eval:
                    return None, dict(evaluations=evals, fail_sub=[str(a1), str(a2)], fail_box=[float(X.a), float(X.b)],
                                      kappa_lower=float(kap), target=float(target), rho=float(rho.b))
                else:
                    mid = X.mid
                    new += [iv.mpf([X.a, mid]), iv.mpf([mid, X.b])]
            boxes = new
    return worst, dict(evaluations=evals, min_V0_lower=float(minV0), rho_max=float(rho_max.b),
                       min_U_over_eps_lower=float((iv.mpf(minV0) - rho_max).a))


SPLIT0 = False


def cell(d1, d2, nsub, with_one_ended=False):
    t0 = time.time()
    em = ivq(EPS)
    tiles = CT.tiles_on(A + d2)
    bs = CT.bootstrap(tiles, em)
    D1, D0r = slab_D_exact(tiles, bs, em)
    B = iv.exp(iv.mpf(max(1.0, float(up(ivq(CH.MU) * (ivq(d2) / ivq(A)) ** 2)))) / 2)
    dS, dSi = delta_bound(d1, d2, B)
    dC, dCi = delta_C_bound(d1, d2, B)
    D2i = ivq(d2)
    rhs = B * (iv.exp(B * D2i * (D1 + D2i * D0r)) - 1)
    if SPLIT0:
        Dtot = iv.sqrt(iv.mpf(dS) ** 2 + iv.mpf(dCi["nonzero_k_max"]) ** 2)
        zeta = iv.mpf(dCi["zeta_upper"])
    else:
        Dtot = iv.sqrt(iv.mpf(dS) ** 2 + iv.mpf(dC) ** 2)
        zeta = iv.mpf(0)
    target = (Dtot + (1 + zeta) * rhs).b
    kap, info = kappa_two_ended(d1, d2, bs, em, target, nsub=nsub)
    out = dict(cell=[str(d1), str(d2)], d=[float(d1), float(d2)], D1_upper=float(D1.b), D0r_upper=float(D0r.b), B=float(B.b),
               Delta_S=float(dS), Delta_C=float(dC), Delta_C_k=dCi["k_at_max"], Delta_tot=float(Dtot.b), rhs_upper=float(rhs.b),
               kappa_info=info)
    out.update(split0=SPLIT0, zeta_upper=float(zeta.b), Delta_C_nonzero_k=dCi["nonzero_k_max"])
    if kap is not None:
        lhs = (iv.mpf(kap) - Dtot) / (1 + zeta)
        out.update(kappa_D_lower=float(kap), lhs_lower=float(lhs.a), ratio_lower=float((lhs / rhs).a), holds=bool(lhs.a > rhs.b))
    else:
        out.update(holds=False)
    if with_one_ended:
        tA = (iv.mpf(dS) + rhs).b
        lA, iA = lhs_angle(d1, d2, bs, em, tA, nsub=nsub)
        if lA is not None:
            lhsA = iv.mpf(lA) - iv.mpf(dS)
            out["one_ended_angle_form"] = dict(free_lower=float(lA), lhs_lower=float(lhsA.a), ratio_lower=float((lhsA / rhs).a))
        else:
            out["one_ended_angle_form"] = dict(holds=False, info=iA)
    out["wall_seconds"] = time.time() - t0
    return out


def grow(start, stop, w0, wmin, nsub):
    up_dir = stop > start
    d, w, cells, t0, last_fail = start, w0, [], time.time(), None
    while True:
        l, h = (d, min(d + w, stop)) if up_dir else (max(d - w, stop), d)
        try:
            r = cell(l, h, nsub)
            ok = r["holds"]
        except AssertionError as exc:
            r, ok = {"cell": [str(l), str(h)], "error": str(exc)}, False
        print(json.dumps(dict(cell=[str(l), str(h)], holds=ok, ratio=r.get("ratio_lower"))), file=sys.stderr, flush=True)
        if ok:
            cells.append({k: r[k] for k in ("cell", "d", "ratio_lower", "kappa_D_lower", "lhs_lower", "rhs_upper", "Delta_S",
                                             "Delta_C", "Delta_tot", "D0r_upper", "D1_upper")} |
                         {"min_U_over_eps_lower": r["kappa_info"]["min_U_over_eps_lower"]})
            d = h if up_dir else l
            if d == stop:
                break
            w = min(2 * w, w0)
        else:
            last_fail = {k: v for k, v in r.items() if k in ("cell", "kappa_info", "Delta_tot", "rhs_upper", "error")}
            w = w / 2
            if w < wmin:
                break
    span = [min(Fraction(c["cell"][0]) for c in cells), max(Fraction(c["cell"][1]) for c in cells)] if cells else None
    return dict(grow=dict(start=str(start), stop=str(stop), w0=str(w0), wmin=str(wmin), nsub=nsub),
                certified_interval=[str(span[0]), str(span[1]), float(span[0]), float(span[1])] if span else None,
                reached_stop=(d == stop), last_failure=last_fail, cells=cells, wall_seconds=time.time() - t0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "grow":
    start, stop, w0, wmin = (Fraction(x) for x in sys.argv[2:6])
    nsub = int(sys.argv[6])
    SPLIT0 = "--split0" in sys.argv
    meta = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, eps_set=f"(0, {EPS}]",
                method="two-ended free bound (DERIVATION_two_ended.md), homogeneous reference, sup-norm bootstrap")
    print(json.dumps(dict(meta=meta, **grow(start, stop, w0, wmin, nsub)), indent=1))
    sys.exit(0)


if __name__ == "__main__":
    nsub = int(sys.argv[1])
    ctrl = "--control" in sys.argv
    specs = [s for s in sys.argv[2:] if s != "--control"]
    meta = dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, eps_set=f"(0, {EPS}]", nsub=nsub,
                method="two-ended free bound (DERIVATION_two_ended.md), homogeneous reference, sup-norm bootstrap")
    cells = []
    for spec in specs:
        lo, hi = (Fraction(x) for x in spec.split(":"))
        r = cell(lo, hi, nsub, with_one_ended=ctrl)
        print(json.dumps(dict(cell=r["cell"], holds=r["holds"], ratio=r.get("ratio_lower"), sec=round(r["wall_seconds"], 1))),
              file=sys.stderr, flush=True)
        cells.append(r)
    print(json.dumps(dict(meta=meta, cells=cells), indent=1))
