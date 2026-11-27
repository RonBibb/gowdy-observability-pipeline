"""Route S, wave B: the remaining inequality (RI) of DERIVATION_S.md section 10.5 at K1 = 2, in interval arithmetic.

With the high band |k| >= 2 bounded by s_lowfields.py (sharp k = +-2 entries, s_hiband.py bounds from |k| >= 4) and the
single low mode k = 0 kept exactly (validated fields from s_lowfields.py), sigma_min(Eff') >= s on all even inputs if
    Gamma + Gamma Lambda Gamma >= 0,   Gamma = Y M_N^{-1} Y*,  Lambda = [[F*F, I], [I, 0]],
where N(th) = Q(th) - eta_h e_h e_h^T - (s^2 + eta_W) I (pointwise positive definite), Y = [P_<; F* M~] maps x to
(g_0, h_0, <F e_g0, M~ x>, <F e_h0, M~ x>), and F e_j is the exact-minus-symbol deviation of the k = 0 coordinate j in
the rows [Row B (eps sqrt((1 - tau)/2) rho); Row C (eps^2 sqrt(1 - tau') W)]. Gamma's entries are theta-integrals of
y_i* N^{-1} y_j over interval cells (rectangle enclosure); positivity is checked on the diagonally scaled midpoint
matrix with Weyl's bound by the Frobenius norm of the radius matrix.

usage: python -B s_ri.py OUT.json LOWFIELDS.json EPS s1 [s2 ...]    (s in units of eps^2)
"""
import json
import math
import os
import sys
import time

import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

A, C, E5 = HB.A, HB.C, HB.E5
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf
NCELL = int(os.environ.get("S_RI_NCELL", "12000"))


def I2(x):
    return iv.mpf([x[0], x[1]])


def cadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cconj(a):
    return (a[0], -a[1])


def cscale(r, a):
    return (r * a[0], r * a[1])


Z = (iv.mpf(0), iv.mpf(0))


def shift_mul(coef, kind):
    """Multiply the trig polynomial {mode: complex} by sin th (kind 's') or cos th (kind 'c')."""
    out = {}
    for mm, cv in coef.items():
        if kind == "s":  # sin th e^{i m th} = (e^{i(m+1)th} - e^{i(m-1)th}) / (2i)
            up_, dn_ = cmul(cv, (iv.mpf(0), iv.mpf(-0.5))), cmul(cv, (iv.mpf(0), iv.mpf(0.5)))
        else:
            up_, dn_ = cscale(iv.mpf(0.5), cv), cscale(iv.mpf(0.5), cv)
        out[mm + 1] = cadd(out.get(mm + 1, Z), up_)
        out[mm - 1] = cadd(out.get(mm - 1, Z), dn_)
    return out


def tp_eval(coef, cj, sj):
    """Evaluate sum_m c_m e^{i m th} on a cell, with cj[m], sj[m] = cos(m th), sin(m th) intervals."""
    re, im = iv.mpf(0), iv.mpf(0)
    for mm, cv in coef.items():
        re = re + cv[0] * cj[mm] - cv[1] * sj[mm]
        im = im + cv[1] * cj[mm] + cv[0] * sj[mm]
    return (re, im)


def main(out, lowf, eps_s, s_list):
    t0 = time.time()
    K_ = HB.constants()
    L = json.load(open(lowf))
    row = L["mixed_floor_from_k2"][eps_s]
    tau, taup = row["tau"], row["tau_prime"]
    eps = iv.mpf(eps_s)
    e2, e4 = eps ** 2, eps ** 4
    t1, t2 = 1 - iv.mpf(tau), 1 - iv.mpf(taup)
    eta_h = e2 * (1 / iv.mpf(tau) - 1) * iv.mpf(row["e_rho_upper"]) ** 2 / 2
    eta_W = e4 * (1 / iv.mpf(taup) - 1) * iv.mpf(row["e_W_upper"]) ** 2
    f0 = {r["m"]: r for r in L["fields"] if r["k"] == 0}
    c0, p1c, Ival = K_["c0"], K_["p1c"], K_["I"]
    # k = 0 deviations (complex intervals) at m = +-1; sign sg = +1 for m = k + 1 = 1
    dP = {"g": {}, "h": {}}
    dQ = {"g": {}, "h": {}}
    drho = {}
    for mm in (1, -1):
        sg = 1 if mm == 1 else -1
        v = f0[mm]["v"]
        dP["g"][mm] = (iv.mpf(0), I2(v["Pg"]) - sg * c0)
        dQ["g"][mm] = (I2(v["Qg"]), iv.mpf(0))
        dP["h"][mm] = (I2(v["Ph"]) + C * p1c / 2, iv.mpf(0))
        dQ["h"][mm] = (iv.mpf(0), I2(v["Qh"]) + sg * E5 * iv.sqrt(A) * Ival / 2)
        drho[mm] = (iv.mpf(0), I2(f0[mm]["rho_im"]) + sg * iv.sqrt(A * C) * p1c)
    # delta W e_j = -2a [sin th dP - e^{1/5} cos th dQ]  (even modes 0, +-2)
    dW = {}
    for j in ("g", "h"):
        sP, cQ = shift_mul(dP[j], "s"), shift_mul(dQ[j], "c")
        modes = set(sP) | set(cQ)
        dW[j] = {mm: cscale(-2 * A, cadd(sP.get(mm, Z), cscale(-E5, cQ.get(mm, Z)))) for mm in modes}
    # rho0* (delta rho e_h0) = T [2 sqrt(ac) p1 sin th u],  T: mode j -> s_j (j even)
    su = shift_mul(drho, "s")
    R = {mm: cscale(2 * iv.sqrt(A * C) * p1c * (1 if (abs(mm) // 2) % 2 == 0 else -1), cv) for mm, cv in su.items()}
    # F*F
    FF = [[None, None], [None, None]]
    for a_, ja in enumerate(("g", "h")):
        for b_, jb in enumerate(("g", "h")):
            acc = Z
            if ja == "h" and jb == "h":
                for mm in drho:
                    acc = cadd(acc, cscale(e2 * t1 / 2, cmul(cconj(drho[mm]), drho[mm])))
            for mm in set(dW[ja]) & set(dW[jb]):
                acc = cadd(acc, cscale(e4 * t2, cmul(cconj(dW[ja][mm]), dW[jb][mm])))
            FF[a_][b_] = acc
    rP, kap, bB = K_["rhoP"], K_["kap"], K_["betaB"]
    hcell = 2 * iv.pi / NCELL
    pre = []
    for i in range(NCELL):
        th = iv.mpf([lo(hcell * i), hi(hcell * (i + 1))])
        cj = {mm: iv.cos(mm * th) for mm in range(-2, 3)}
        sj = {mm: iv.sin(mm * th) for mm in range(-2, 3)}
        cs, sn = cj[1], sj[1]
        ag, ah = -2 * A * E5 * cs, 2 * A * sn
        bh = bB * cs
        wg = 2 * A * (rP * sn ** 2 - E5 * cs ** 2)
        wh = 2 * A * kap * sn * cs
        qgg = e2 * ag ** 2 + e4 * t2 * wg ** 2
        qhh = e2 * (ah ** 2 + t1 * bh ** 2) + e4 * t2 * wh ** 2
        qgh = e2 * ag * ah + e4 * t2 * wg * wh
        detQ = e4 * t1 * (ag * bh) ** 2 + e2 * e4 * t2 * (ag * wh - ah * wg) ** 2 + e2 * e4 * t1 * t2 * (bh * wg) ** 2
        dWg, dWh = tp_eval(dW["g"], cj, sj), tp_eval(dW["h"], cj, sj)
        Rt = tp_eval(R, cj, sj)
        y = [((iv.mpf(1), iv.mpf(0)), Z), (Z, (iv.mpf(1), iv.mpf(0))),
             (cscale(e4 * t2 * wg, dWg), cscale(e4 * t2 * wh, dWg)),
             (cscale(e4 * t2 * wg, dWh), cadd(cscale(e2 * t1 / 2, Rt), cscale(e4 * t2 * wh, dWh)))]
        pre.append((qgg, qhh, qgh, detQ, y))
    print(json.dumps({"precomputed_cells": NCELL, "wall_s": time.time() - t0}), flush=True)
    results = []
    for s_ in s_list:
        sig = (iv.mpf(s_) * e2) ** 2 + eta_W
        G = [[Z for _ in range(4)] for _ in range(4)]
        okN = True
        wgt = hcell / (2 * iv.pi)
        for qgg, qhh, qgh, detQ, y in pre:
            ngg, nhh = qgg - sig, qhh - eta_h - sig
            detN = detQ - eta_h * qgg - sig * (qgg + qhh - eta_h) + sig ** 2
            if lo(detN) <= 0 or lo(ngg) <= 0:
                okN = False
                break
            Ni = ((nhh / detN, -qgh / detN), (-qgh / detN, ngg / detN))
            Ny = [(cadd(cscale(Ni[0][0], yy[0]), cscale(Ni[0][1], yy[1])), cadd(cscale(Ni[1][0], yy[0]), cscale(Ni[1][1], yy[1])))
                  for yy in y]
            for a_ in range(4):
                for b_ in range(a_, 4):
                    val = cadd(cmul(cconj(y[a_][0]), Ny[b_][0]), cmul(cconj(y[a_][1]), Ny[b_][1]))
                    G[a_][b_] = cadd(G[a_][b_], cscale(wgt, val))
        if not okN:
            results.append({"s_over_eps2": s_, "N_positive": False})
            print(json.dumps(results[-1]), flush=True)
            continue
        for a_ in range(4):
            for b_ in range(a_):
                G[a_][b_] = cconj(G[b_][a_])
        Lam = [[FF[0][0], FF[0][1], (iv.mpf(1), iv.mpf(0)), Z], [FF[1][0], FF[1][1], Z, (iv.mpf(1), iv.mpf(0))],
               [(iv.mpf(1), iv.mpf(0)), Z, Z, Z], [Z, (iv.mpf(1), iv.mpf(0)), Z, Z]]
        GL = [[Z] * 4 for _ in range(4)]
        for a_ in range(4):
            for b_ in range(4):
                acc = Z
                for c_ in range(4):
                    acc = cadd(acc, cmul(G[a_][c_], Lam[c_][b_]))
                GL[a_][b_] = acc
        H = [[Z] * 4 for _ in range(4)]
        for a_ in range(4):
            for b_ in range(4):
                acc = G[a_][b_]
                for c_ in range(4):
                    acc = cadd(acc, cmul(GL[a_][c_], G[c_][b_]))
                H[a_][b_] = acc
        dsc = [1 / math.sqrt(float(mpf(G[a_][a_][0].mid))) for a_ in range(4)]
        Hm = np.zeros((4, 4), complex)
        Hr = np.zeros((4, 4))
        for a_ in range(4):
            for b_ in range(4):
                re, im = H[a_][b_]
                Hm[a_, b_] = dsc[a_] * dsc[b_] * complex(float(mpf(re.mid)), float(mpf(im.mid)))
                Hr[a_, b_] = dsc[a_] * dsc[b_] * (float(mpf(re.delta)) / 2 + float(mpf(im.delta)) / 2)
        Hm = (Hm + Hm.conj().T) / 2
        lam = np.linalg.eigvalsh(Hm)
        rad = float(np.linalg.norm(Hr)) + 1e-12 * float(np.abs(Hm).max())
        res_s = {"s_over_eps2": s_, "N_positive": True, "lambda_min_scaled_midpoint": float(lam[0]), "radius_frobenius": rad,
                 "certified_psd": bool(lam[0] - rad > 0), "eigs_scaled_midpoint": [float(x) for x in lam],
                 "Gamma_diag": [float(mpf(G[a_][a_][0].mid)) for a_ in range(4)],
                 "Gamma_rel_halfwidth_diag": [float(mpf(G[a_][a_][0].delta) / 2 / abs(mpf(G[a_][a_][0].mid))) for a_ in range(4)]}
        results.append(res_s)
        print(json.dumps(res_s), flush=True)
    ent_all = {}
    for b in ("Pg", "Ph", "Qg", "Qh"):
        k0max = max(r["dev_upper"][b] for r in L["fields"] if r["k"] == 0)
        ent_all[b] = max(k0max, row["entry_upper"][b])
    dv_all = iv.sqrt(sum((2 * iv.mpf(x)) ** 2 for x in ent_all.values()))
    v_all = K_["v0norm"] + dv_all
    for r_ in results:
        if r_.get("certified_psd"):
            sg_, gl = HB.glue(iv.mpf(r_["s_over_eps2"]) * e2, iv.mpf(hi(v_all)), eps_s)
            fullf = iv.mpf(lo(sg_)) - iv.mpf(HB.SA_M[eps_s]) * eps ** 3
            r_["full_map_floor_over_eps2_all_inputs"] = dn(fullf / e2)
            r_["glue_all_inputs"] = gl
    res = {"eps": float(eps_s), "tau": tau, "tau_prime": taup, "entry_upper_all_even": ent_all,
           "v_norm_upper_all_even": upf(v_all), "eta_h_over_eps4": float(mpf((eta_h / e4).mid)),
           "eta_W_over_eps4": float(mpf((eta_W / e4).mid)), "ncell": NCELL,
           "FF": [[[float(mpf(FF[a_][b_][0].mid)), float(mpf(FF[a_][b_][1].mid))] for b_ in range(2)] for a_ in range(2)],
           "results": results, "wall_s": time.time() - t0,
           "label": "interval quadrature of Gamma; PSD of Gamma + Gamma Lambda Gamma by Weyl's bound on the scaled midpoint"}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4:]])
