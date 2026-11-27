"""Route S, wave B: validated first-order fields of the low even modes k = 0, +-2 at d = pi/2, their deviations from
the leading symbol of DERIVATION_S.md section 10.2, a check against 6B's matrix, and the high-band floor from |k| >= 2
with these sharp entries at k = +-2 and the explicit bounds of s_hiband.py from |k| >= 4.

Enclosures: EPD modes by the referee's validated Taylor steps (ref_homog_cell: propagate, series, tails, eval_series;
imported read-only); Duhamel integrals by the midpoint rule with the remainder bounded through an enclosure of the
integrand's derivative on each cell, |int_cell F - h F(mid)| <= width(F'(cell)) h^2 / 8; the piece [c_lo, c] of length
< 1e-11 is bounded by its sup. Fields for an even input of unit amplitude, output m = k +- 1 (complex basis):
  u1_m(c)  = int_a^c G_m(c, s) (-i E_h e^{-1/5} sin((k -+ 1) tau)) ds,  G_m(c, s) = (s/a)[phi1(s) phi2(c) - phi2(s) phi1(c)],
  w1_m(c)  = -1/2 e^{-1/5} sin(md)/m + (1/m) int_a^c sin(m(c - s)) S_Q(s) ds  (+ p1(c) w0(c)/2 at k = 0, where w0(c) != 0),
  wt1_m(c) = (1/m) int_a^c sin(m(c - s)) S_P(s) ds,   rho_m = -i c [k p1'(c) U_k(c) +- p1(c) U_k'(c)],
with the sources of DERIVATION_S.md section 10.2.

usage: python -B s_lowfields.py OUT.json NPZ
"""
import json
import math
import sys
import time
from fractions import Fraction as Fr

import numpy as np

V2 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2"
V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, f"{V2}/referee_route1/two_ended")
sys.path.insert(0, V3S)
import ref_homog_cell as RC  # noqa: E402
import s_hiband as HB  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

A, C, D, E5 = HB.A, HB.C, HB.D, HB.E5
CL = Fr(357079632679, 10 ** 11)
CH = CL + Fr(1, 10 ** 11)
HSTEP = Fr(1, 8)
NSUB = 64
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf


class Sol:
    """y'' + y'/t + n^2 y = 0 on [2, CH] with y(2) = y0, y'(2) = y1."""

    def __init__(self, n, y0, y1):
        segs, _ = RC.propagate(n, RC.I(y0), RC.I(y1), RC.A0, CH, HSTEP)
        self.steps = []
        for b, h, Y0, Y1 in segs:
            cs = RC.series(b, Y0, Y1, n)
            tv, td = RC.tails(b, h, n, cs)
            self.steps.append((b, h, cs, tv, td))

    def on(self, tlo, thi):
        for b, h, cs, tv, td in self.steps:
            if b <= tlo and thi <= b + h:
                s = iv.mpf([lo(RC.I(tlo - b)), hi(RC.I(thi - b))])
                return RC.eval_series(cs, s, tv, td)
        raise ValueError((tlo, thi))


def cells(steps):
    for b, h, *_ in steps:
        end = min(b + h, CL)
        if end <= b:
            continue
        for j in range(NSUB):
            tlo, thi = b + (end - b) * j / NSUB, b + (end - b) * (j + 1) / NSUB
            yield tlo, thi


def quad(Fpair, fns, steps):
    """Enclosure of int_2^c F, Fpair(t, vals) -> (F, F'), fns: name -> callable(tlo, thi) giving (y, y') enclosures."""
    tot = iv.mpf(0)
    for tlo, thi in cells(steps):
        mid = (tlo + thi) / 2
        tm = RC.I(mid)
        tc = iv.mpf([lo(RC.I(tlo)), hi(RC.I(thi))])
        Fm = Fpair(tm, {k: f(mid, mid) for k, f in fns.items()})[0]
        dFc = Fpair(tc, {k: f(tlo, thi) for k, f in fns.items()})[1]
        h = RC.I(thi - tlo)
        rem = (hi(dFc) - lo(dFc)) * hi(h) ** 2 / 8
        tot = tot + h * Fm + iv.mpf([-rem, rem])
    Ft = Fpair(iv.mpf([lo(RC.I(CL)), hi(RC.I(CH))]), {k: f(CL, CH) for k, f in fns.items()})[0]
    r = hi(abs(Ft)) * hi(RC.I(CH - CL))
    return tot + iv.mpf([-r, r])


def fields(k, m, P1, sols, K_):
    """Enclosures for even k, odd m = k +- 1 (unit input): imaginary parts of u1, wt1, rho; real w1; u_m(c)."""
    sg = 1 if m == k + 1 else -1
    nm, ak = abs(m), abs(k)
    f1, f2 = sols[(nm, 1, 0)], sols[(nm, 0, 1)]
    Bc, Ac = f1.on(CL, CH)[0], f2.on(CL, CH)[0]  # phi1(c), phi2(c)
    um = Ac
    p1 = lambda tl, th: P1.on(tl, th)
    if ak == 0:
        U = lambda tl, th: (A * iv.log(iv.mpf([lo(RC.I(tl)), hi(RC.I(th))]) / A), A / iv.mpf([lo(RC.I(tl)), hi(RC.I(th))]))
    else:
        U = lambda tl, th: sols[(ak, 0, 1)].on(tl, th)
    ns = k - sg
    K0 = 2 * E5 ** 2 / A

    def Fu(t, v):
        (y1, d1), (y2, d2) = v["f1"], v["f2"]
        Phi, dPhi = Ac * y1 - Bc * y2, Ac * d1 - Bc * d2
        tau = t - 2
        return K0 * Phi * iv.sin(ns * tau), K0 * (dPhi * iv.sin(ns * tau) + ns * Phi * iv.cos(ns * tau))

    def Fw(t, v):
        pv, pd = v["p1"]
        ppd = -pd / t - pv
        tau = t - 2
        ck, sk_ = iv.cos(k * tau), iv.sin(k * tau)
        sm, cm = iv.sin(m * (C - t)), iv.cos(m * (C - t))
        if sg == 1:
            S = -(pd * ck + pv * sk_) / E5
            dS = -(ppd * ck - k * pd * sk_ + pd * sk_ + k * pv * ck) / E5
        else:
            S = (-pd * ck + pv * sk_) / E5
            dS = (-ppd * ck + k * pd * sk_ + pd * sk_ + k * pv * ck) / E5
        return sm * S, -m * cm * S + sm * dS

    def Fwt(t, v):
        Uv, Ud = v["U"]
        Udd = -Ud / t - k * k * Uv
        tau = t - 2
        st, ct = iv.sin(tau), iv.cos(tau)
        sm, cm = iv.sin(m * (C - t)), iv.cos(m * (C - t))
        if sg == 1:
            S = -(st * Ud - k * ct * Uv)
            dS = -(ct * Ud + st * Udd + k * st * Uv - k * ct * Ud)
        else:
            S = st * Ud + k * ct * Uv
            dS = ct * Ud + st * Udd - k * st * Uv + k * ct * Ud
        return sm * S, -m * cm * S + sm * dS

    steps = P1.steps
    Iu = quad(Fu, {"f1": f1.on, "f2": f2.on}, steps)
    Iw = quad(Fw, {"p1": p1}, steps)
    Iwt = quad(Fwt, {"U": U}, steps)
    p1c, p1dc = P1.on(CL, CH)
    u1_im = -Iu / E5
    w1 = -iv.sin(m * D) / (2 * m * E5) + Iw / m
    if k == 0:
        # k = 0 only: w0(c) = e^{-1/5} d is not zero, so the OQ reading carries p1 w0 = (1/2) p1(c) e^{-1/5} d at m = +-1
        w1 = w1 + p1c * D / (2 * E5)
    wt_im = Iwt / m
    Uc, Udc = U(CL, CH)
    rho_im = -C * (k * p1dc * Uc + sg * p1c * Udc)
    smd = iv.sin(m * D)
    n2 = 1 + 2 * m * m
    v = dict(Pg=u1_im / um, Ph=m * rho_im / (n2 * um), Qg=m * E5 * w1 / smd, Qh=m * E5 * wt_im / smd)
    sk = (-1) ** (ak // 2)
    v0 = dict(Pg=sg * K_["c0"], Ph=-C * K_["p1c"] / 2, Qg=iv.mpf(0), Qh=-sg * E5 * iv.sqrt(A) * K_["I"] / 2)
    rho0_im = -sg * iv.sqrt(A * C) * K_["p1c"] * sk
    dev = {b: abs(v[b] - v0[b]) for b in v}
    dev["rho"] = abs(rho_im - rho0_im)
    return dict(u1_im=u1_im, w1=w1, wt_im=wt_im, rho_im=rho_im, um=um, Uc=Uc, Udc=Udc, v=v, dev=dev,
                kUc=abs(k * Uc), dUp=abs(Udc - iv.sqrt(A / C) * sk))


def mixed_floor(eps_s, K_, low, cells_):
    """High-band floor from |k| >= 2: per-entry sup = max(validated k = +-2 deviations, s_hiband bounds at K = 4)."""
    er4 = HB.errors(4, K_)
    ent = {}
    for b in ("Pg", "Ph", "Qg", "Qh"):
        vmax = max(hi(r["dev"][b]) for (k, m), r in low.items() if abs(k) == 2)
        ent[b] = max(vmax, hi(er4["entry"][b]))
    dv = iv.sqrt(sum((2 * iv.mpf(x)) ** 2 for x in ent.values()))
    eW = 2 * A * E5 * dv
    sac = iv.sqrt(A / C)
    K4 = iv.mpf(4)
    B4 = iv.exp(HB.MU * HB.DL / K4)
    kU = max(max(hi(r["kUc"]) for (k, m), r in low.items() if abs(k) == 2), hi(sac * HB.MU * HB.DL * B4 / K4))
    dU = max(max(hi(r["dUp"]) for (k, m), r in low.items() if abs(k) == 2),
             hi(sac * HB.MU * HB.DL * B4 * (1 / K4 + 1 / (2 * C * K4 ** 2))))
    erho = 2 * C * (abs(K_["p1dc"]) * kU + abs(K_["p1c"]) * dU)
    eps = float(eps_s)
    e = iv.mpf(eps_s)
    best = (-1.0, None, None)
    arr = cells_[1]
    for tau in (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999, 0.99999):
        for taup in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            eta_h = eps ** 2 * (1 / tau - 1) * float(hi(erho)) ** 2 / 2
            eta_W = eps ** 4 * (1 / taup - 1) * float(hi(eW)) ** 2
            val = HB.floor_float(arr, eps, tau, taup, eta_h, eta_W)
            if val > best[0]:
                best = (val, tau, taup)
    row = {"K1": 2, "entry_upper": {b: float(x) for b, x in ent.items()}, "dv_upper": upf(dv), "e_W_upper": upf(eW),
           "e_rho_upper": upf(erho), "tau": best[1], "tau_prime": best[2]}
    if best[1] is not None:
        tau, taup = best[1], best[2]
        eta_h = e ** 2 * (1 / iv.mpf(tau) - 1) * iv.mpf(hi(erho)) ** 2 / 2
        eta_W = e ** 4 * (1 / iv.mpf(taup) - 1) * iv.mpf(hi(eW)) ** 2
        ref = HB.floor_rig(cells_[0], eps_s, tau, taup, eta_h, eta_W)
        if ref is not None:
            vnorm = K_["v0norm"] + dv
            sg_, gl = HB.glue(iv.mpf(lo(ref)), iv.mpf(hi(vnorm)), eps_s)
            fullf = iv.mpf(lo(sg_)) - iv.mpf(HB.SA_M[eps_s]) * e ** 3
            row.update({"refined_floor_over_eps2": dn(ref / e ** 2), "glue": gl,
                        "full_map_floor_over_eps2": dn(fullf / e ** 2) if lo(fullf) > 0 else None})
    return row


def main(out, npz):
    t0 = time.time()
    K_ = HB.constants()
    P1 = RC.P1(CH)
    sols = {}
    for n in (1, 3):
        sols[(n, 1, 0)], sols[(n, 0, 1)] = Sol(n, 1, 0), Sol(n, 0, 1)
    sols[(2, 0, 1)] = Sol(2, 0, 1)
    low = {}
    for k in (0, 2, -2):
        for m in (k + 1, k - 1):
            low[(k, m)] = fields(k, m, P1, sols, K_)
            print(json.dumps({"k": k, "m": m, "dev_upper": {b: upf(x) for b, x in low[(k, m)]["dev"].items()},
                              "wall_s": time.time() - t0}), flush=True)
    # check against 6B's matrix (numerically observed)
    z = np.load(npz)
    K, M = int(z["K"]), int(z["M"])
    nm = 2 * M + 1
    R0, R1 = z["R0"], z["R1"]
    a, c = 2.0, 2 + math.pi / 2
    ePhc = math.exp(0.2) * math.sqrt(a / c)
    chk = []
    for (k, m), r in low.items():
        br = math.sqrt(1 + m * m)
        got = {"u1": R1[m + M, 2 * K + 1 + k + K] / br, "w1": R1[nm + m + M, 2 * K + 1 + k + K] / (ePhc * br),
               "wt1": R1[nm + m + M, k + K] / (ePhc * br), "rho": R1[2 * nm + m + M, k + K], "um": R0[m + M, m + K] / br}
        enc = {"u1": 1j * float(mpf(r["u1_im"].mid)), "w1": float(mpf(r["w1"].mid)), "wt1": 1j * float(mpf(r["wt_im"].mid)),
               "rho": 1j * float(mpf(r["rho_im"].mid)), "um": float(mpf(r["um"].mid))}
        rad = {"u1": r["u1_im"], "w1": r["w1"], "wt1": r["wt_im"], "rho": r["rho_im"], "um": r["um"]}
        chk.append({"k": k, "m": m, "abs_diff_vs_6B": {q: float(abs(got[q] - enc[q])) for q in got},
                    "enclosure_halfwidth": {q: float(mpf(rad[q].delta) / 2) for q in rad}})
    cell_ = HB.cell_data(K_)
    mixed = {e: mixed_floor(e, K_, low, cell_) for e in ("3e-4", "1e-4")}
    res = {"fields": [{"k": k, "m": m, **{q: [dn(r[q]), upf(r[q])] for q in ("u1_im", "w1", "wt_im", "rho_im", "um", "Uc", "Udc")},
                       "v": {b: [dn(x), upf(x)] for b, x in r["v"].items()},
                       "dev_upper": {b: upf(x) for b, x in r["dev"].items()}} for (k, m), r in low.items()],
           "check_vs_6B": chk, "mixed_floor_from_k2": mixed, "nsub_per_step": NSUB, "wall_s": time.time() - t0,
           "label": "interval enclosures (validated Taylor steps and midpoint quadrature with a derivative remainder); "
                    "check against 6B numerically observed"}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"check_vs_6B": chk, "mixed": mixed}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
