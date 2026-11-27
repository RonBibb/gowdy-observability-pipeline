"""Route S, wave C: the order-1 floor of Eff'^(1) = Omega Eff' Omega^{-1} (Omega = <k> mode by mode) on ALL even inputs,
by the inequality (RI) of DERIVATION_S.md 10.5 with the even modes |k| < K1 kept exactly, in interval arithmetic.

High band |k| >= K1: the bounds of s_hiband1.py at order 1 (weight commutators by Schur; Row A's absorbed by the
tau_A-split, Row B's into e_rho1, Row C's into e_W1). Low band: validated first-order fields of every even |k| < K1
(s_lowfields.fields), weighted by <m>/<k>, give the exact deviations F e_j of each low coordinate j in the three
rows [eps sqrt(1 - tau_A) (Row A); eps sqrt((1 - tau)/2) (Row B, rho-space); eps^2 sqrt(1 - tau') (Row C)]. Then
  ||Eff'^(1) x||^2 - s^2 ||x||^2 >= <x, M_N x> + z* Lambda z,  z = Y x,  Y = [P_<; F* M~],  Lambda = [[F*F, I], [I, 0]],
  N(th) = Q(th) - eta_h e_h e_h^T - (s^2 + eta_W + eta_A) I,
and sigma_min(Eff'^(1)) >= s if Gamma + Gamma Lambda Gamma > 0, Gamma = Y M_N^{-1} Y*. Gamma's entries are exact finite
sums of the y-coefficients against the Fourier coefficients of N^{-1}, which are enclosed by interval quadrature on a
quarter period (N(th + pi) = N(th), N(-th) = D N(th) D): gg, hh by cosines, gh by sines. Positivity: interval LDL*
pivot test on D H D (s_ri_ldl.ldl_pivots). The full-map floor follows with the order-1 elimination constants and S-a
at order 1 (s_bound_tele.py).

usage: python -B s_ri1.py OUT.json SA1.json EPS K1 s1 [s2 ...]
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
import s_hiband1 as H1  # noqa: E402
import s_lowfields as LF  # noqa: E402
from s_ri import cadd, cmul, cconj, cscale, Z  # noqa: E402
from s_ri_ldl import ldl_pivots  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

A, C, E5 = HB.A, HB.C, HB.E5
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf
NQ = int(os.environ.get("S_RI1_NCELL", "24000"))
ONE = (iv.mpf(1), iv.mpf(0))


def R_(x):
    return (x, iv.mpf(0))


def I_(x):
    return (iv.mpf(0), x)


def padd(d, mm, val):
    d[mm] = cadd(d.get(mm, Z), val)


def polymul(f, u):
    """product of trigonometric polynomials {mode: complex interval}"""
    out = {}
    for a, ca in f.items():
        for b, cb in u.items():
            padd(out, a + b, cmul(ca, cb))
    return out


def inner(u, v):
    acc = Z
    for mm in set(u) & set(v):
        acc = cadd(acc, cmul(cconj(u[mm]), v[mm]))
    return acc


def main(out, sa1, eps_s, K1, s_list):
    t0 = time.time()
    eps = float(eps_s)
    e = iv.mpf(eps_s)
    e2, e4 = e ** 2, e ** 4
    K_ = HB.constants()
    c0, p1c, Ival, rP, kap, bB = K_["c0"], K_["p1c"], K_["I"], K_["rhoP"], K_["kap"], K_["betaB"]
    a = A
    # ---- high band at K1 (order 1): bounds and the best taus, as in s_hiband1 ----
    cells, arr = HB.cell_data(K_)
    er = HB.errors(K1, K_)
    Kk = iv.mpf(K1)
    sq = iv.sqrt(1 + E5 ** 2)
    d1, d1m, d2, g1 = 1 / Kk, 1 / (Kk - 1), 2 / Kk, 1 + 1 / Kk
    cA = 2 * a * sq * d1
    erho1 = g1 * er["e_rho"] + 2 * iv.sqrt(a * C) * abs(p1c) * d1
    eW1 = (2 * a * E5 + 2 * a * sq * d1m) * g1 * er["dv"] + a * d2 * iv.sqrt((rP + E5) ** 2 + kap ** 2)
    cAh, erh, eWh = float(hi(cA)), float(hi(erho1)), float(hi(eW1))
    best = (-1.0, None)
    for om_A in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        for om in (1e-2, 1e-3, 1e-4, 1e-5):
            for taup in (0.05, 0.1, 0.2, 0.3, 0.5):
                tA, tau = 1 - om_A, 1 - om
                eta_h = eps ** 2 * (1 / tau - 1) * erh ** 2 / 2
                eta_rest = eps ** 4 * (1 / taup - 1) * eWh ** 2 + eps ** 2 * (1 / tA - 1) * cAh ** 2
                v = H1.floor_float(arr, eps, tA, tau, taup, eta_h, eta_rest)
                if v > best[0]:
                    best = (v, (tA, tau, taup))
    tA, tau, taup = best[1]
    if os.environ.get("S_RI1_OMA"):
        tA = 1 - float(os.environ["S_RI1_OMA"])
    if os.environ.get("S_RI1_OM"):
        tau = 1 - float(os.environ["S_RI1_OM"])
    if os.environ.get("S_RI1_TAUP"):
        taup = float(os.environ["S_RI1_TAUP"])
    eta_h = e2 * (1 / iv.mpf(tau) - 1) * iv.mpf(erh) ** 2 / 2
    eta_W = e4 * (1 / iv.mpf(taup) - 1) * iv.mpf(eWh) ** 2
    eta_A = e2 * (1 / iv.mpf(tA) - 1) * iv.mpf(cAh) ** 2
    s_hi = H1.floor_rig(cells, eps_s, tA, tau, taup, eta_h, eta_W + eta_A)
    s_hi_f = dn(s_hi / e2) if s_hi is not None else None
    print(json.dumps({"K1": K1, "high_band_order1_floor_over_eps2": s_hi_f, "taus": [tA, tau, taup], "wall_s": time.time() - t0}), flush=True)
    t1_, t2_, tA1 = 1 - iv.mpf(tau), 1 - iv.mpf(taup), 1 - iv.mpf(tA)
    # ---- validated low fields ----
    P1 = LF.RC.P1(LF.CH)
    sols = {}
    for n in range(1, K1, 2):
        sols[(n, 1, 0)], sols[(n, 0, 1)] = LF.Sol(n, 1, 0), LF.Sol(n, 0, 1)
    for n in range(2, K1 - 1, 2):
        sols[(n, 0, 1)] = LF.Sol(n, 0, 1)
    ks = list(range(-(K1 - 2), K1 - 1, 2))
    low = {}
    for k in ks:
        for m in (k + 1, k - 1):
            low[(k, m)] = LF.fields(k, m, P1, sols, K_)
    print(json.dumps({"low_fields": len(low), "wall_s": time.time() - t0}), flush=True)
    om = lambda q: iv.sqrt(1 + iv.mpf(q) ** 2)
    sq_ac = iv.sqrt(a * C)
    # Ra1 column entries from an odd/even source mode j to output j +- 1: P part 2a sin th, Q part -2a e^{1/5} cos th
    raP = lambda sgn: I_(-a) if sgn == 1 else I_(a)       # 2a sin th: coefficient at j + 1 is -i a, at j - 1 is +i a
    raQ = R_(-a * E5)                                     # -2a e^{1/5} cos th: -a e^{1/5} at j +- 1
    # symbol trigonometric polynomials
    aG = {1: R_(-a * E5), -1: R_(-a * E5)}
    aH = {1: I_(-a), -1: I_(a)}
    wG = {0: R_(a * (rP - E5)), 2: R_(-a * (rP + E5) / 2), -2: R_(-a * (rP + E5) / 2)}
    wH = {2: I_(-a * kap / 2), -2: I_(a * kap / 2)}
    rhoS = {1: I_(-sq_ac * p1c), -1: I_(sq_ac * p1c)}    # 2 sqrt(ac) p1 sin th
    coords = [(k, cpt) for k in ks for cpt in ("g", "h")]
    n = len(coords)
    dA, dRho, dW = [], [], []
    for (k, cpt) in coords:
        sk = (-1) ** (abs(k) // 2)
        wk = om(k)
        dAj, dRj, Wj, W0j = {}, {}, {}, {}
        for m in (k + 1, k - 1):
            sg = 1 if m == k + 1 else -1
            r = low[(k, m)]
            ratio = om(m) / wk
            # Row A
            entry = raQ if cpt == "g" else raP(sg)
            padd(dAj, m, cscale(ratio - 1, entry))
            # Row B (h only)
            if cpt == "h":
                rho = I_(r["rho_im"])
                rho0 = I_(-sg * sq_ac * p1c * sk)
                padd(dRj, m, cadd(cscale(ratio, rho), cscale(iv.mpf(-1), rho0)))
            # v and v0 at odd mode m
            v = r["v"]
            if cpt == "g":
                vP, vQ = I_(v["Pg"]), R_(v["Qg"])
                vP0, vQ0 = I_(sg * c0), Z
            else:
                vP, vQ = R_(v["Ph"]), I_(v["Qh"])
                vP0, vQ0 = R_(-C * p1c / 2), I_(-sg * E5 * iv.sqrt(a) * Ival / 2)
            for sg2 in (1, -1):
                m2 = m + sg2
                termP, termQ = cmul(raP(sg2), vP), cmul(raQ, vQ)
                termP0, termQ0 = cmul(raP(sg2), vP0), cmul(raQ, vQ0)
                padd(Wj, m2, cscale(iv.mpf(-1), cadd(termP, termQ)))
                padd(W0j, m2, cscale(iv.mpf(-1), cadd(termP0, termQ0)))
        if cpt == "g":
            for mm, cf in ((k, -a * E5), (k + 2, -a * E5 / 2), (k - 2, -a * E5 / 2)):
                padd(Wj, mm, R_(cf))
                padd(W0j, mm, R_(cf))
        dWj = {}
        for mm in set(Wj) | set(W0j):
            padd(dWj, mm, cadd(cscale(om(mm) / wk, Wj.get(mm, Z)), cscale(iv.mpf(-1), W0j.get(mm, Z))))
        dA.append(dAj)
        dRho.append(dRj)
        dW.append(dWj)
    # F*F with the row weights
    FF = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            FF[i][j] = cadd(cadd(cscale(e2 * tA1, inner(dA[i], dA[j])), cscale(e2 * t1_ / 2, inner(dRho[i], dRho[j]))),
                            cscale(e4 * t2_, inner(dW[i], dW[j])))
    # y functionals: coordinates, then M~* F e_j (2-vector trigonometric polynomials {mode: (g, h)})
    ys = []
    for (k, cpt) in coords:
        ys.append({k: (ONE, Z) if cpt == "g" else (Z, ONE)})
    for j in range(n):
        yg, yh = {}, {}
        for mm, val in polymul(aG, dA[j]).items():
            padd(yg, mm, cscale(e2 * tA1, val))
        for mm, val in polymul(aH, dA[j]).items():
            padd(yh, mm, cscale(e2 * tA1, val))
        for mm, val in polymul(rhoS, dRho[j]).items():
            sT = 1 if (abs(mm) // 2) % 2 == 0 else -1
            padd(yh, mm, cscale(e2 * t1_ / 2 * sT, val))
        for mm, val in polymul(wG, dW[j]).items():
            padd(yg, mm, cscale(e4 * t2_, val))
        for mm, val in polymul(wH, dW[j]).items():
            padd(yh, mm, cscale(e4 * t2_, val))
        modes = set(yg) | set(yh)
        ys.append({mm: (yg.get(mm, Z), yh.get(mm, Z)) for mm in modes})
    nmax = 0
    for y in ys:
        for y2 in ys:
            nmax = max(nmax, max(abs(p - q) for p in y for q in y2))
    nlist = list(range(0, nmax + 1, 2))
    print(json.dumps({"n_coords": n, "Gamma_dim": 2 * n, "max_fourier_order": nmax, "wall_s": time.time() - t0}), flush=True)
    results = []
    hq = (iv.pi / 2) / NQ
    for s_ in s_list:
        sig = (iv.mpf(s_) * e2) ** 2 + eta_W + eta_A
        acc = {nn: [iv.mpf(0), iv.mpf(0), iv.mpf(0)] for nn in nlist}
        okN = True
        for i in range(NQ):
            th = iv.mpf([lo(hq * i), hi(hq * (i + 1))])
            cs, sn = iv.cos(th), iv.sin(th)
            ag, ah = -2 * a * E5 * cs, 2 * a * sn
            bh = bB * cs
            wg = 2 * a * (rP * sn ** 2 - E5 * cs ** 2)
            wh = 2 * a * kap * sn * cs
            qgg = e2 * tA1 * ag ** 2 + e4 * t2_ * wg ** 2
            qhh = e2 * (tA1 * ah ** 2 + t1_ * bh ** 2) + e4 * t2_ * wh ** 2
            qgh = e2 * tA1 * ag * ah + e4 * t2_ * wg * wh
            detQ = e4 * tA1 * t1_ * (ag * bh) ** 2 + e2 * e4 * tA1 * t2_ * (ag * wh - ah * wg) ** 2 + e2 * e4 * t1_ * t2_ * (bh * wg) ** 2
            ngg, nhh = qgg - sig, qhh - eta_h - sig
            detN = detQ - eta_h * qgg - sig * (qgg + qhh - eta_h) + sig ** 2
            if lo(detN) <= 0 or lo(ngg) <= 0:
                okN = False
                break
            igg, ihh, igh = nhh / detN, ngg / detN, -qgh / detN
            w = hq * 2 / iv.pi
            for nn in nlist:
                cn, snn = iv.cos(nn * th), iv.sin(nn * th)
                acc[nn][0] += w * igg * cn
                acc[nn][1] += w * ihh * cn
                acc[nn][2] += w * igh * snn
        if not okN:
            results.append({"s_over_eps2": s_, "N_positive": False})
            print(json.dumps(results[-1]), flush=True)
            continue

        def Nhat(d):
            if d % 2:
                return (Z, Z, Z)
            g_, h_, x_ = acc[abs(d)]
            sgn = 1 if d >= 0 else -1
            return (R_(g_), R_(h_), I_(-sgn * x_))       # gh entry: -i (2/pi) int igh sin(n th), odd in n

        G = [[Z] * (2 * n) for _ in range(2 * n)]
        for i in range(2 * n):
            for j in range(i, 2 * n):
                tot = Z
                for p, (yg_p, yh_p) in ys[i].items():
                    for q, (yg_q, yh_q) in ys[j].items():
                        ng, nh, ngh = Nhat(p - q)
                        vg = cadd(cmul(ng, yg_q), cmul(ngh, yh_q))
                        vh = cadd(cmul(ngh, yg_q), cmul(nh, yh_q))
                        tot = cadd(tot, cadd(cmul(cconj(yg_p), vg), cmul(cconj(yh_p), vh)))
                G[i][j] = tot
        for i in range(2 * n):
            for j in range(i):
                G[i][j] = cconj(G[j][i])
        Lam = [[Z] * (2 * n) for _ in range(2 * n)]
        for i in range(n):
            for j in range(n):
                Lam[i][j] = FF[i][j]
            Lam[i][n + i] = ONE
            Lam[n + i][i] = ONE
        GL = [[Z] * (2 * n) for _ in range(2 * n)]
        for i in range(2 * n):
            for j in range(2 * n):
                tot = Z
                for c_ in range(2 * n):
                    if Lam[c_][j] is not Z:
                        tot = cadd(tot, cmul(G[i][c_], Lam[c_][j]))
                GL[i][j] = tot
        H = [[None] * (2 * n) for _ in range(2 * n)]
        for i in range(2 * n):
            for j in range(2 * n):
                tot = G[i][j]
                for c_ in range(2 * n):
                    tot = cadd(tot, cmul(GL[i][c_], G[c_][j]))
                H[i][j] = tot
        dsc = [1 / math.sqrt(float(mpf(G[i][i][0].mid))) for i in range(2 * n)]
        Sc = [[cscale(iv.mpf(dsc[i]) * iv.mpf(dsc[j]), H[i][j]) for j in range(2 * n)] for i in range(2 * n)]
        piv, ok = ldl_pivots(Sc, list(range(2 * n)))
        Hm = np.array([[complex(float(mpf(Sc[i][j][0].mid)), float(mpf(Sc[i][j][1].mid))) for j in range(2 * n)] for i in range(2 * n)])
        Hm = (Hm + Hm.conj().T) / 2
        res_s = {"s_over_eps2": s_, "N_positive": True, "ldl_certified_pd": ok, "ldl_pivot_lower_min": min(float(mpf(p.a)) for p in piv),
                 "ldl_npivots": len(piv), "info_eig_min_scaled_midpoint": float(np.linalg.eigvalsh(Hm)[0]),
                 "max_halfwidth_scaled": max(float(mpf(Sc[i][j][q].delta)) / 2 for i in range(2 * n) for j in range(2 * n) for q in (0, 1)),
                 "wall_s": time.time() - t0}
        results.append(res_s)
        print(json.dumps(res_s), flush=True)
    # ---- full map at order 1 ----
    sa = json.load(open(sa1))
    row1 = [r for r in sa["rows"] if r["eps0"] == eps_s][0]
    M1, rho2 = iv.mpf(row1["M_upper"]), iv.mpf(row1["R2_norm_upper"])
    gam = iv.mpf(HB.GAMMA)
    al1 = 2 * a * E5 + 2 * a * sq * (iv.sqrt(iv.mpf(5)) - iv.sqrt(iv.mpf(2))) / iv.sqrt(iv.mpf(2))
    al2 = 2 * a * E5 * (iv.mpf(1) / 2 + iv.sqrt(iv.mpf(10)) / iv.sqrt(iv.mpf(2)) / 2)
    # nu^(1): Schur with per-entry maxima of |v| <m>/<k>: low band validated, high band |v0| + entry error, times (1 + 1/K1)
    mags = {}
    for b in ("Pg", "Ph", "Qg", "Qh"):
        lowm = max(hi(abs(low[(k, m)]["v"][b]) * om(m) / om(k)) for (k, m) in low)
        v0b = {"Pg": c0, "Ph": C * abs(p1c) / 2, "Qg": iv.mpf(0), "Qh": E5 * iv.sqrt(a) * Ival / 2}[b]
        highm = hi((v0b + er["entry"][b]) * (1 + 1 / iv.mpf(K1 - 1)))
        mags[b] = max(lowm, highm)
    nu = iv.sqrt(sum((2 * iv.mpf(x)) ** 2 for x in mags.values()))
    for r_ in results:
        if r_.get("ldl_certified_pd"):
            sig_ = iv.mpf(r_["s_over_eps2"]) * e2
            den = 1 - e2 * rho2 / gam
            kap_o, lam_o, beta = e * nu / den, (1 / gam) / den, e * al1 / gam
            C2 = rho2 + al2 + beta * rho2
            A1 = 1 + beta + e2 * C2 * lam_o
            sp = sig_ - e2 * C2 * kap_o
            sg_ = sp / ((1 + kap_o) * A1 + sp * lam_o)
            fullf = iv.mpf(lo(sg_)) - M1 * e ** 3
            r_["full_map_order1_floor_over_eps2"] = dn(fullf / e2)
            r_["elimination"] = {"nu1_upper": upf(nu), "alpha1_upper": upf(al1), "alpha2_upper": upf(al2), "rho2_1": float(rho2.b),
                                 "M1": float(M1.b), "loss_over_eps2": upf(C2 * kap_o)}
    res = {"eps": eps, "K1": K1, "order_s": 1, "high_band_floor_over_eps2": s_hi_f, "taus": [tA, tau, taup],
           "eta_over_eps4": {"h": float(mpf((eta_h / e4).mid)), "W": float(mpf((eta_W / e4).mid)), "A": float(mpf((eta_A / e4).mid))},
           "n_coords": n, "ncell_quarter": NQ, "results": results, "nu1_mags": {b: float(x) for b, x in mags.items()},
           "wall_s": time.time() - t0, "label": "interval-certified (RI at order 1, low modes exact, LDL* decision); see docstring"}
    json.dump(res, open(out, "w"), indent=1)


def I2(x):
    return iv.mpf([x[0], x[1]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), [float(x) for x in sys.argv[5:]])
