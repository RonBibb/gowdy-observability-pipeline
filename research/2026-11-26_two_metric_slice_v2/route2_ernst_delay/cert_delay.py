"""Interval certification of the reverse inequality over delay intervals (route 2, own implementation).

Modes
  flat  : eq. (ernst-reverse)  sqrt((1-s_2d)/2) > 2(exp(2d(d D0 + D1)) - 1)   [prop:ernst-node-metrics]
  gauge : the same argument run in the orthonormal frame rotated by phi(t,th) = phi_c(th) - int_t^c om_t,
          phi_c = A sin(k0 th)/k0, A = q eps u'(c):  omega~_t = 0,
          |omega~_th| <= e_c + (c-t) Fmax, |d_th omega~_th| <= e'_c + (c-t) Gmax,
          s~_2d uses the angle Dpsi + phi_c(th+2d) - phi_c(th);
          D~1 = 2(e_c + d Fmax),  D~0 = sup||Mtilde|| + (e_c + d Fmax)^2 + e'_c + d Gmax.
Every quantity is enclosed over the whole delay cell [d1, d2] (and eps cell) with mpmath.iv.

Usage:
  python -B cert_delay.py controls                          > controls.json
  python -B cert_delay.py sweep <mode> <eps_lo> <eps_hi>    > sweep_<mode>.json
  python -B cert_delay.py box <mode> <d_lo> <d_hi> <eps_lo> <eps_hi> <n_eps> > box.json
"""
import json
import math
import platform
import sys
import time

import mpmath

import ivcore as C

iv = C.iv
TWO_PI = 2 * iv.pi
PHI_INV = (iv.sqrt(5) - 1) / 2
X_TOP = 0.36            # slab and seed certification range in t - a


def golden(m):
    return iv.pi / (m + PHI_INV)


def t_edges(top):
    e = [0.0, 0.00025, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005]
    x = 0.0075
    while x < top + 1e-12:
        e.append(round(x, 6))
        x += 0.0025
    return e


def _up(v):
    return math.nextafter(float(v), math.inf)


SCRATCH = "/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route2"


def slab_table(eps, top=X_TOP, n_th=256):
    """Per t-box sups over one period in th (x = k0 th in [0, 2pi)); floats rounded upward.
    Cached in SCRATCH under a key built from the exact eps endpoints, top and n_th."""
    import os
    key = "slab_%s_%s_%s_%d.json" % (mpmath.nstr(eps.a, 25), mpmath.nstr(eps.b, 25), top, n_th)
    path = os.path.join(SCRATCH, key)
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    rows = []
    edges = t_edges(top)
    for j in range(len(edges) - 1):
        x1, x2 = edges[j], edges[j + 1]
        u, up = C.seed_cell(mpmath.mpf(x1), mpmath.mpf(x2))
        T = C.A + iv.mpf([x1, x2])
        sup = dict(M0=0, om=0, Mt=0, Ftth=0, dFtth=0)
        for k in range(n_th):
            X = iv.mpf([(TWO_PI * k / n_th).a, (TWO_PI * (k + 1) / n_th).b])
            b = C.slab_box(T, u, up, X, eps)
            for key in sup:
                sup[key] = max(sup[key], b[key])
        rows.append(dict(x1=x1, x2=x2, **{k: _up(v) for k, v in sup.items()}))
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rows, fh)
    os.replace(tmp, path)
    return rows


def slab_max(rows, key, d2):
    vals = [r[key] for r in rows if r["x1"] < d2]
    assert rows[-1]["x2"] >= d2, "slab table too short"
    return max(vals)


def gauge_consts(uc, upc, eps):
    wmax = (eps * uc).b
    W = iv.mpf([-wmax, wmax])
    F, Pw = C.geod(W)
    inv_dev = abs(1 / F - 1).b
    Aamp = (C.Q * eps * upc).b
    e_c = iv.mpf(Aamp) * inv_dev
    ep_c = iv.mpf(Aamp) * (C.K0 * iv.mpf(inv_dev) + iv.mpf((abs(Pw) / F).b) * iv.mpf((eps * C.K0 * uc).b))
    return e_c.b, ep_c.b


def cell_rhs(mode, d1, d2, eps, rows, uc, upc):
    if mode == "flat":
        D0 = slab_max(rows, "M0", d2)
        D1 = 2 * slab_max(rows, "om", d2)
        return C.rhs_upper(d2, D0, D1), dict(D0=float(D0), D1=float(D1))
    e_c, ep_c = gauge_consts(uc, upc, eps)
    Fm, Gm = slab_max(rows, "Ftth", d2), slab_max(rows, "dFtth", d2)
    dd = iv.mpf(d2)
    om = iv.mpf(e_c) + dd * iv.mpf(Fm)
    D1 = (2 * om).b
    D0 = (iv.mpf(slab_max(rows, "Mt", d2)) + om * om + iv.mpf(ep_c) + dd * iv.mpf(Gm)).b
    return C.rhs_upper(d2, D0, D1), dict(D0=float(D0), D1=float(D1), e_c=float(e_c), ep_c=float(ep_c),
                                         Fmax=float(Fm), Gmax=float(Gm))


def cell_lhs(mode, d1, d2, eps, uc, upc, target, tol=0.05, n0=64, min_w=2.0 ** -22, max_eval=8000,
             w_acc=2.0 ** -9):
    """Certified lower bound of sqrt((1-s_2d)/2) (flat) or its gauge version over th and d in [d1, d2].
    Boxes are refined while their lower bound is below target or more than tol below the best upper estimate.
    Returns (lower bound or None if a box at minimum width stays below target, stats)."""
    D = iv.mpf([d1, d2])
    Phi = 2 * C.K0 * D
    Aamp = C.Q * eps * upc
    boxes = [iv.mpf([(TWO_PI * k / n0).a, (TWO_PI * (k + 1) / n0).b]) for k in range(n0)]
    best_up = mpmath.inf
    final_lo = mpmath.inf
    n_eval, fail_box = 0, None
    while boxes:
        new = []
        for X in boxes:
            N, Dd, U2, Up2 = C.tangent_pair_terms(uc, upc, X, Phi, eps)
            dphi = None if mode == "flat" else (2 * Aamp / C.K0) * iv.cos(X + Phi / 2) * iv.sin(Phi / 2)
            lo2 = C.lhs_sq_lower(N, Dd, U2, Up2, dphi)
            Xm = iv.mpf(X.mid)
            Nm, Dm, U2m, Up2m = C.tangent_pair_terms(uc, upc, Xm, Phi, eps)
            dphim = None if mode == "flat" else (2 * Aamp / C.K0) * iv.cos(Xm + Phi / 2) * iv.sin(Phi / 2)
            hi2m = C.lhs_sq_upper(Nm, Dm, U2m, Up2m, dphim)
            n_eval += 2
            best_up = min(best_up, mpmath.sqrt(hi2m))
            lo = mpmath.sqrt(lo2) if (lo2 is not None and lo2 > 0) else mpmath.mpf(0)
            width = X.b - X.a
            if lo > target and (lo >= best_up * (1 - tol) or width < w_acc):
                final_lo = min(final_lo, lo)
            elif width < min_w or n_eval > max_eval:
                if lo > target:
                    final_lo = min(final_lo, lo)
                else:
                    fail_box = dict(x=[float(X.a), float(X.b)], lhs_lower=float(lo), target=float(target))
                    return None, dict(evaluations=n_eval, fail_box=fail_box, best_upper_estimate=float(best_up))
            else:
                mid = X.mid
                new += [iv.mpf([X.a, mid]), iv.mpf([mid, X.b])]
        boxes = new
    return final_lo, dict(evaluations=n_eval, best_upper_estimate=float(best_up))


def tangent_norm_lower(uc, upc, eps, n=64):
    lo = mpmath.inf
    for k in range(n):
        X = iv.mpf([(TWO_PI * k / n).a, (TWO_PI * (k + 1) / n).b])
        cs = iv.cos(X)
        F, Pw = C.geod(eps * uc * cs)
        # |U_th| = eps |(k0 u P_w sin x, q u' cos x / F)|; the factor eps is applied once, at its lower end.
        al = C.K0 * uc * Pw
        be = C.Q * upc / F
        U2 = (al ** 2 + be ** 2) / 2 + (be ** 2 - al ** 2) / 2 * iv.cos(2 * X)
        lo = min(lo, U2.a)
    return float((iv.mpf(eps.a) * iv.sqrt(iv.mpf(lo))).a) if lo > 0 else 0.0


def certify_cell(mode, d1, d2, eps, rows, sharp_tol=0.05, w_acc=2.0 ** -9):
    uc, upc = C.seed_cell(d1, d2)
    if not (uc.a > 0 and upc.a > 0):
        return dict(ok=False, reason="seed sign", d=[float(d1), float(d2)])
    rhs, consts = cell_rhs(mode, d1, d2, eps, rows, uc, upc)
    lhs, st = cell_lhs(mode, d1, d2, eps, uc, upc, rhs, tol=sharp_tol, w_acc=w_acc)
    tn = tangent_norm_lower(uc, upc, eps)
    ok = lhs is not None and tn > 0
    out = dict(ok=bool(ok), d=[float(d1), float(d2)], rhs_upper=float(rhs), tangent_norm_lower=tn,
               evaluations=st["evaluations"], lhs_best_upper_estimate=st["best_upper_estimate"], **consts)
    if lhs is not None:
        out["lhs_lower"] = float(lhs)
        out["ratio_lower"] = float(mpmath.mpf(lhs) / mpmath.mpf(rhs))
    else:
        out["fail_box"] = st["fail_box"]
    return out


GROW_TOL = 0.05   # refinement tolerance used by grow(); box() relaxes it (certification only needs lhs > rhs)


def grow(mode, d_start, direction, eps, rows, d_stop, r0=0.02, rmax=0.06, rmin=2e-4):
    """Contiguous cells from d_start towards d_stop (or until certification fails at relative width rmin)."""
    cells, d, r = [], mpmath.mpf(d_start), r0
    last_fail = None
    while True:
        if direction > 0:
            d2 = min(d * (1 + r), mpmath.mpf(d_stop)) if d_stop is not None else d * (1 + r)
            d1 = d
        else:
            d1 = max(d * (1 - r), mpmath.mpf(d_stop)) if d_stop is not None else d * (1 - r)
            d2 = d
        if d2 >= X_TOP:
            return cells, dict(stop="slab table end", at=float(d))
        t_cell = time.time()
        res = certify_cell(mode, d1, d2, eps, rows, sharp_tol=GROW_TOL)
        print(json.dumps(dict(cell=[float(d1), float(d2)], ok=res["ok"], ratio=res.get("ratio_lower"),
                              evals=res["evaluations"], sec=round(time.time() - t_cell, 2))), file=sys.stderr, flush=True)
        if res["ok"]:
            cells.append(res)
            d = d2 if direction > 0 else d1
            if d_stop is not None and ((direction > 0 and d >= d_stop) or (direction < 0 and d <= d_stop)):
                return cells, dict(stop="reached target", at=float(d))
            r = min(r * 1.5, rmax)
        else:
            last_fail = res
            r /= 2
            if r < rmin:
                return cells, dict(stop="certification failed at minimum relative width", at=float(d),
                                   failing_cell=last_fail)


def controls():
    eps = iv.mpf("0.12")
    t0 = time.time()
    mono = C.certify_seed_monotone(X_TOP, 720)
    rows = slab_table(eps)
    res = {}
    for m in (16, 48):
        dd = golden(m)
        for mode in ("flat", "gauge"):
            r_own = certify_cell(mode, dd.a, dd.b, eps, rows, sharp_tol=1e-4, w_acc=2.0 ** -20)
            res[f"m{m}_{mode}_slab_to_d"] = r_own
        # v1 convention: D0, D1 over [a, a+d16] for both delays
        if m == 48:
            d16 = golden(16)
            uc, upc = C.seed_cell(dd.a, dd.b)
            rhs, consts = cell_rhs("flat", dd.a, d16.b, eps, rows, uc, upc)
            rhs = C.rhs_upper(dd.b, consts["D0"], consts["D1"])
            lhs, st = cell_lhs("flat", dd.a, dd.b, eps, uc, upc, rhs, tol=1e-4, w_acc=2.0 ** -20)
            res["m48_flat_slab_to_d16_v1_convention"] = dict(lhs_lower=float(lhs), rhs_upper=float(rhs),
                                                             ratio_lower=float(mpmath.mpf(lhs) / rhs), **consts)
    return dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, seed_terms=C.NT,
                seed_monotone=mono, slab_rows=len(rows), results=res, wall_seconds=time.time() - t0)


def sweep(mode, eps_lo, eps_hi):
    eps = iv.mpf([eps_lo, eps_hi]) if eps_lo != eps_hi else iv.mpf(eps_lo)
    t0 = time.time()
    mono = C.certify_seed_monotone(X_TOP, 720)
    assert mono["monotone"]
    rows = slab_table(eps)
    d16, d48 = golden(16), golden(48)
    segs = {}
    if mode == "flat":
        segs["d48_down"] = grow(mode, d48.a, -1, eps, rows, None)
        segs["d48_up_to_d16"] = grow(mode, d48.b, +1, eps, rows, d16.a)
        segs["d16_up"] = grow(mode, d16.b, +1, eps, rows, None)
    else:
        segs["d48_down"] = grow(mode, d48.a, -1, eps, rows, None)
        segs["d48_up_to_d16"] = grow(mode, d48.b, +1, eps, rows, d16.a)
        segs["d16_up"] = grow(mode, d16.b, +1, eps, rows, None)
    out = {}
    for k, (cells, stop) in segs.items():
        out[k] = dict(stop=stop, n_cells=len(cells),
                      span=[min(c["d"][0] for c in cells), max(c["d"][1] for c in cells)] if cells else None,
                      min_ratio_lower=min((c["ratio_lower"] for c in cells), default=None), cells=cells)
    lo = out["d48_down"]["span"][0]
    hi = out["d16_up"]["span"][1]
    connected = (out["d48_up_to_d16"]["stop"]["stop"] == "reached target")
    return dict(platform=platform.platform(), mode=mode, eps=[eps_lo, eps_hi], seed_monotone=mono,
                certified_interval=[lo, hi] if connected else None, connected=connected,
                segments=out, slab=rows, wall_seconds=time.time() - t0)


def box(mode, d_lo, d_hi, eps_lo, eps_hi, n_eps):
    global GROW_TOL
    GROW_TOL = 0.5
    t0 = time.time()
    mono = C.certify_seed_monotone(X_TOP, 720)
    assert mono["monotone"]
    e_edges = [mpmath.mpf(eps_lo) + (mpmath.mpf(eps_hi) - mpmath.mpf(eps_lo)) * j / n_eps for j in range(n_eps + 1)]
    strips = []
    all_ok = True
    for j in range(n_eps):
        eps = iv.mpf([e_edges[j], e_edges[j + 1]])
        rows = slab_table(eps, top=min(X_TOP, round(float(d_hi) + 0.01, 4)))
        cells, stop = grow(mode, mpmath.mpf(d_lo), +1, eps, rows, mpmath.mpf(d_hi), r0=0.02, rmax=0.05)
        ok = stop["stop"] == "reached target"
        all_ok &= ok
        strips.append(dict(eps=[float(e_edges[j]), float(e_edges[j + 1])], ok=ok, stop=stop, n_cells=len(cells),
                           min_ratio_lower=min((c["ratio_lower"] for c in cells), default=None),
                           cells=[dict(d=c["d"], ratio_lower=c["ratio_lower"], tangent_norm_lower=c["tangent_norm_lower"])
                                  for c in cells]))
        print(json.dumps(dict(progress=j, eps=strips[-1]["eps"], ok=ok, t=time.time() - t0)), file=sys.stderr, flush=True)
    return dict(platform=platform.platform(), mode=mode, box=dict(d=[d_lo, d_hi], eps=[eps_lo, eps_hi]),
                n_eps_cells=n_eps, box_certified=bool(all_ok), seed_monotone=mono, strips=strips,
                wall_seconds=time.time() - t0)


def bridge(half_width="1e-10"):
    """Cells [d - h, d + h] around both saved delays, overlapping the control cells and the ends of the sweep segments
    (segment endpoints are 53-bit roundings of the 30-digit delay enclosures)."""
    eps = iv.mpf("0.12")
    rows = slab_table(eps)
    h = mpmath.mpf(half_width)
    res = {}
    for m in (16, 48):
        dd = golden(m)
        lo = mpmath.mpf(dd.a) - h
        hi = mpmath.mpf(dd.b) + h
        assert lo < dd.a and hi > dd.b
        for mode in ("flat", "gauge"):
            res[f"m{m}_{mode}"] = certify_cell(mode, lo, hi, eps, rows)
    return dict(half_width=half_width, results=res)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, mpmath.mpf):
        return float(o)
    return o


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "controls":
        res = controls()
    elif what == "sweep":
        res = sweep(sys.argv[2], sys.argv[3], sys.argv[4])
    elif what == "bridge":
        res = bridge()
    elif what == "box":
        res = box(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]))
    else:
        raise SystemExit(__doc__)
    print(json.dumps(_jsonable(res), indent=1))
