"""Route S, wave C: the order-1 floor on ALL even inputs by the inequality (RI) in the pointwise (y, y') form.

Inputs x = Omega y, ||x||^2 = int |v|^2 with v = (y, y') in C^4 (components g, h, g', h'). For a reading row that is
multiplication by f, ||Omega M_f y||^2 = int |f y|^2 + |f y' + f' y|^2 is pointwise in v; the twisted row rho0 is
pointwise in v after th -> th + pi/2 (s_hiband1y.py). With the even modes |k| < K1 kept exactly,
  exact readings = symbol(y) + F y_< + D y_>,
F e_j the order-0 exact-minus-symbol deviation of the low coordinate j (Rows B and C; Row A is exact), D the high-band
deviation, bounded at order 1 by e_rho1, e_W1 (s_hiband1y.py). The tau-splits of Rows B and C give, on every v that
comes from an input,
  ||Eff'^(1) x||^2 - s^2 ||x||^2 >= int v* N v + z* Lambda z,  z = Y v,  Lambda = [[F*F, I], [I, 0]],
  N(th) = Q4(th) - eta_h (e_h e_h^T + e_h' e_h'^T) - (s^2 + eta_W) I,
with Y = [P_<; F* M~] written as functionals of v: x_k = <(e_k, i k e_k) / <k>, v>, and
<Omega u, Omega M_f y> = <f u + f' u', y> + <f u', y'>. The right side is >= 0 for every v in L^2(C^4), hence for every
input, if Gamma + Gamma Lambda Gamma > 0, Gamma = Y N^{-1} Y*. N^{-1} is enclosed per theta cell in the basis
t1 = (a_g, a_h, 0, 0), t2 = (0, 0, a_g, a_h), t3, t4 spanning the null space of the Row A pair (Row A enters only the
t1, t2 block, exactly), through the 2 x 2 Schur complement S on (t3, t4), whose determinant is a Cauchy-Binet sum of
squares minus the shift terms. Fourier coefficients of N^{-1} by interval quadrature on a quarter period
(N(th + pi) = N(th), N(-th) = D4 N(th) D4, D4 = diag(1, -1, -1, 1)). Positivity: interval LDL* pivot test (s_ri_ldl)
on Gu + Gu Lambda Gu, Gu = mid(Gamma) + diag(row sums of the radius of Gamma) >= Gamma (a point matrix, so only
rounding widths), and, as a second test, on Gamma~ + Gamma~ Lambda Gamma~, Gamma~ = Gamma + delta diag(Gamma): Gamma <= Gamma~ suffices, and it removes the near-null
directions of Gamma (scaled eigenvalues ~1e-9) that the interval widths cannot resolve. A floating-point evaluation of the
same Gamma is printed first as a feasibility check and to pick delta (the largest scanned delta whose float
minimum eigenvalue is >= 0.9 delta, unless S_RI1Y_DELTA is set); it is not a bound.

usage: python -B s_ri1y.py OUT.json SA1.json EPS K1 s1 [s2 ...]     (S_RI1Y_FLOAT=1 stops after the float check)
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
import s_lowfields as LF  # noqa: E402
from s_ri import cadd, cmul, cconj, cscale, Z  # noqa: E402
from s_ri1 import R_, I_, padd, polymul  # noqa: E402
from s_ri_ldl import ldl_pivots  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

A, C, E5 = HB.A, HB.C, HB.E5
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf
NQ = int(os.environ.get("S_RI1Y_NCELL", "24000"))
TRIGX = os.environ.get("S_RI1Y_TRIGX") == "1"
ONE = (iv.mpf(1), iv.mpf(0))
TAUS = {8: (0.99999, 0.5), 12: (0.99999, 0.3), 16: (0.99999, 0.3), 32: (0.9999, 0.1)}
EVEN = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 3), (1, 2)]
FLOATG = {}
ODD = [(0, 1), (0, 2), (1, 3), (2, 3)]


def fl(x):
    return float(mpf(iv.mpf(x).mid))


def cm(c):
    return complex(fl(c[0]), fl(c[1]))


def deriv(f):
    return {m: cmul((iv.mpf(0), iv.mpf(m)), c) for m, c in f.items()}


def scale_tp(r, f):
    return {m: cscale(r, c) for m, c in f.items()}


def add_tp(f, g):
    out = dict(f)
    for m, c in g.items():
        padd(out, m, c)
    return out


def twist(f):
    """(S f)(phi) = f(phi - pi/2): the coefficient at m times (-i)^m"""
    rot = {0: ONE, 1: (iv.mpf(0), iv.mpf(-1)), 2: (iv.mpf(-1), iv.mpf(0)), 3: (iv.mpf(0), iv.mpf(1))}
    return {m: cmul(rot[m % 4], c) for m, c in f.items()}


def vec4(comps):
    modes = set()
    for f in comps:
        modes |= set(f)
    return {m: [f.get(m, Z) for f in comps] for m in modes}


def float_check(ys, FF, cst, s_, M=8192):
    a_, E_, rP_, k_, b_, wA_, wB_, wC_, etah_, etaW_, e2_ = cst
    th = 2 * np.pi * np.arange(M) / M
    cs, sn, c2, s2 = np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)
    z = np.zeros(M)
    ag, ah, agd, ahd = -2 * a_ * E_ * cs, 2 * a_ * sn, 2 * a_ * E_ * sn, 2 * a_ * cs
    wg, wh = a_ * (rP_ - E_) - a_ * (rP_ + E_) * c2, a_ * k_ * s2
    wgd, whd = 2 * a_ * (rP_ + E_) * s2, 2 * a_ * k_ * c2
    rows = [(wA_, [ag, ah, z, z]), (wA_, [agd, ahd, ag, ah]), (wB_, [z, b_ * cs, z, z]), (wB_, [z, b_ * sn, z, -b_ * cs]),
            (wC_, [wg, wh, z, z]), (wC_, [wgd, whd, wg, wh])]
    N = np.zeros((M, 4, 4))
    for w, r in rows:
        R = np.stack(r, axis=1)
        N += w * R[:, :, None] * R[:, None, :]
    sig = (s_ * e2_) ** 2 + etaW_
    N -= np.diag([sig, sig + etah_, sig, sig + etah_])[None]
    lmin = float(np.linalg.eigvalsh(N)[:, 0].min())
    if lmin <= 0:
        return {"s_over_eps2": s_, "float_N_min_eig_over_eps4": lmin / e2_ ** 2}
    Nh = np.fft.fft(np.linalg.inv(N), axis=0) / M
    mx = max(abs(p) for y in ys for p in y)
    nm = 2 * mx + 1
    Yf = np.zeros((len(ys), nm * 4), complex)
    for i, y in enumerate(ys):
        for p, vec in y.items():
            for c in range(4):
                Yf[i, (p + mx) * 4 + c] = cm(vec[c])
    BT = np.zeros((nm * 4, nm * 4), complex)
    for p in range(-mx, mx + 1):
        for q in range(-mx, mx + 1):
            BT[(p + mx) * 4:(p + mx) * 4 + 4, (q + mx) * 4:(q + mx) * 4 + 4] = Nh[(p - q) % M]
    G = Yf.conj() @ BT @ Yf.T
    n = len(FF)
    Lam = np.zeros((2 * n, 2 * n), complex)
    Lam[:n, :n] = np.array([[cm(FF[i][j]) for j in range(n)] for i in range(n)])
    Lam[:n, n:] = np.eye(n)
    Lam[n:, :n] = np.eye(n)
    dsc = 1 / np.sqrt(G.diagonal().real)
    Gs = dsc[:, None] * G * dsc[None, :]
    Gs = (Gs + Gs.conj().T) / 2
    Ls = Lam / dsc[:, None] / dsc[None, :]
    scan = {}
    for dl in (0.0, 1e-6, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0):
        Gt = Gs + dl * np.eye(len(Gs))
        Ht = Gt + Gt @ Ls @ Gt
        scan[dl] = float(np.linalg.eigvalsh((Ht + Ht.conj().T) / 2)[0])
    best = (None, max([dl for dl, v in scan.items() if dl > 0 and v >= 0.9 * dl], default=None))
    FLOATG[s_] = G
    return {"s_over_eps2": s_, "float_N_min_eig_over_eps4": lmin / e2_ ** 2,
            "float_eig_scaled_Gamma_lowest": [float(x) for x in np.linalg.eigvalsh(Gs)[:6]],
            "float_eig_min_scaled_Htilde_by_delta": {str(k): v for k, v in scan.items()},
            "delta_largest_with_eigmin_ge_0.9delta": best[1]}


def main(out, sa1, eps_s, K1, s_list):
    t0 = time.time()
    eps = float(eps_s)
    e = iv.mpf(eps_s)
    e2, e4 = e ** 2, e ** 4
    K_ = HB.constants()
    c0, p1c, Ival, rP, kap, bB = K_["c0"], K_["p1c"], K_["I"], K_["rhoP"], K_["kap"], K_["betaB"]
    a = A
    tau, taup = TAUS[K1]
    if os.environ.get("S_RI1Y_OM"):
        tau = 1 - float(os.environ["S_RI1Y_OM"])
    if os.environ.get("S_RI1Y_TAUP"):
        taup = float(os.environ["S_RI1Y_TAUP"])
    er = HB.errors(K1, K_)
    Kk = iv.mpf(K1)
    erho1 = (1 + 1 / Kk) * er["e_rho"]
    eW1 = (2 * a * E5 + 2 * a * iv.sqrt(1 + E5 ** 2) / (Kk - 1)) * (1 + 1 / Kk) * er["dv"]
    erh, eWh = iv.mpf(hi(erho1)), iv.mpf(hi(eW1))
    eta_h = e2 * (1 / iv.mpf(tau) - 1) * erh ** 2 / 2
    eta_W = e4 * (1 / iv.mpf(taup) - 1) * eWh ** 2
    t1_, t2_ = 1 - iv.mpf(tau), 1 - iv.mpf(taup)
    wA, wB, wC = e2, e2 * t1_, e4 * t2_
    wts = {"A": wA, "B": wB, "C": wC}
    # ---- validated low fields ----
    use_cache = bool(os.environ.get("S_RI1Y_LOWCACHE")) and os.path.exists(os.environ["S_RI1Y_LOWCACHE"])
    P1, sols = None, {}
    if not use_cache:
        P1 = LF.RC.P1(LF.CH)
        for nn in range(1, K1, 2):
            sols[(nn, 1, 0)], sols[(nn, 0, 1)] = LF.Sol(nn, 1, 0), LF.Sol(nn, 0, 1)
        for nn in range(2, K1 - 1, 2):
            sols[(nn, 0, 1)] = LF.Sol(nn, 0, 1)
    ks = list(range(-(K1 - 2), K1 - 1, 2))
    low = {}
    cache = os.environ.get("S_RI1Y_LOWCACHE")

    def enc1(y):
        sg, mn, ex, _ = mpf(y)._mpf_
        return [-int(mn) if sg else int(mn), int(ex)]

    def enc(x):
        x = iv.mpf(x)
        return [enc1(x.a), enc1(x.b)]

    def dec(t):
        import mpmath
        return iv.mpf([mpmath.ldexp(mpf(t[0][0]), t[0][1]), mpmath.ldexp(mpf(t[1][0]), t[1][1])])

    if cache and os.path.exists(cache):
        raw = json.load(open(cache))
        for key, r in raw.items():
            k_, m_ = (int(z) for z in key.split(","))
            low[(k_, m_)] = {"rho_im": dec(r["rho_im"]), "v": {b: dec(r["v"][b]) for b in r["v"]}}
    else:
        for k in ks:
            for m in (k + 1, k - 1):
                low[(k, m)] = LF.fields(k, m, P1, sols, K_)
        if cache:
            try:
                json.dump({f"{k_},{m_}": {"rho_im": enc(r["rho_im"]), "v": {b: enc(r["v"][b]) for b in ("Pg", "Ph", "Qg", "Qh")}}
                           for (k_, m_), r in low.items()}, open(cache, "w"))
            except Exception as ex:  # the cache only saves time
                print(json.dumps({"low_cache_not_written": str(ex)}), flush=True)
    print(json.dumps({"K1": K1, "low_fields": len(low), "taus": [tau, taup], "wall_s": time.time() - t0}), flush=True)
    om = lambda q: iv.sqrt(1 + iv.mpf(q) ** 2)
    sq_ac = iv.sqrt(a * C)
    raP = lambda sgn: I_(-a) if sgn == 1 else I_(a)
    raQ = R_(-a * E5)
    wG = {0: R_(a * (rP - E5)), 2: R_(-a * (rP + E5) / 2), -2: R_(-a * (rP + E5) / 2)}
    wH = {2: I_(-a * kap / 2), -2: I_(a * kap / 2)}
    wGd, wHd = deriv(wG), deriv(wH)
    rhoT = {1: R_(-sq_ac * p1c), -1: R_(-sq_ac * p1c)}   # 2 sqrt(ac) p1 sin(phi - pi/2)
    rhoTd = deriv(rhoT)
    coords = [(k, cpt) for k in ks for cpt in ("g", "h")]
    n = len(coords)
    uB, uW = [], []
    for (k, cpt) in coords:
        sk = (-1) ** (abs(k) // 2)
        wk = om(k)
        uBj, uWj = {}, {}
        for m in (k + 1, k - 1):
            sg = 1 if m == k + 1 else -1
            r = low[(k, m)]
            if cpt == "h":
                drho = cadd(I_(r["rho_im"]), I_(sg * sq_ac * p1c * sk))
                padd(uBj, m, cscale(1 / wk, drho))
            v = r["v"]
            if cpt == "g":
                dvP, dvQ = cadd(I_(v["Pg"]), I_(-sg * c0)), R_(v["Qg"])
            else:
                dvP = cadd(R_(v["Ph"]), R_(C * p1c / 2))
                dvQ = cadd(I_(v["Qh"]), I_(sg * E5 * iv.sqrt(a) * Ival / 2))
            for sg2 in (1, -1):
                padd(uWj, m + sg2, cscale(-1 / wk, cadd(cmul(raP(sg2), dvP), cmul(raQ, dvQ))))
        uB.append(uBj)
        uW.append(uWj)

    def wnorm(u1, u2):
        acc = Z
        for mm in set(u1) & set(u2):
            acc = cadd(acc, cscale(1 + iv.mpf(mm) ** 2, cmul(cconj(u1[mm]), u2[mm])))
        return acc

    FF = [[cadd(cscale(wB / 2, wnorm(uB[i], uB[j])), cscale(wC, wnorm(uW[i], uW[j]))) for j in range(n)] for i in range(n)]
    ys = []
    for (k, cpt) in coords:
        val, dval = (1 / om(k), iv.mpf(0)), (iv.mpf(0), iv.mpf(k) / om(k))
        ys.append({k: [val, Z, dval, Z]} if cpt == "g" else {k: [Z, val, Z, dval]})
    for j in range(n):
        ut = twist(uB[j])
        utd = deriv(ut)
        uw, uwd = uW[j], deriv(uW[j])
        Bh = add_tp(polymul(rhoT, ut), polymul(rhoTd, utd))
        Bhd = polymul(rhoT, utd)
        Cg = add_tp(polymul(wG, uw), polymul(wGd, uwd))
        Ch = add_tp(polymul(wH, uw), polymul(wHd, uwd))
        comps = [scale_tp(wC, Cg), add_tp(scale_tp(wB / 2, Bh), scale_tp(wC, Ch)), scale_tp(wC, polymul(wG, uwd)),
                 add_tp(scale_tp(wB / 2, Bhd), scale_tp(wC, polymul(wH, uwd)))]
        ys.append(vec4(comps))
    nmax = max(abs(p - q) for y in ys for y2 in ys for p in y for q in y2)
    nlist = list(range(0, nmax + 1, 2))
    print(json.dumps({"n_coords": n, "Gamma_dim": 2 * n, "max_fourier_order": nmax, "wall_s": time.time() - t0}), flush=True)
    cst = (fl(a), fl(E5), fl(rP), fl(kap), fl(bB), fl(wA), fl(wB), fl(wC), fl(eta_h), fl(eta_W), fl(e2))
    fres = []
    delta = {}
    for s_ in s_list:
        fres.append(float_check(ys, FF, cst, s_))
        print(json.dumps(fres[-1]), flush=True)
        if fres[-1].get("delta_largest_with_eigmin_ge_0.9delta"):
            delta[s_] = fres[-1]["delta_largest_with_eigmin_ge_0.9delta"]
    if os.environ.get("S_RI1Y_DELTA"):
        delta = {"all": float(os.environ["S_RI1Y_DELTA"])}
    res = {"eps": eps, "K1": K1, "order_s": 1, "taus": [tau, taup], "e_rho1_upper": upf(erho1), "e_W1_upper": upf(eW1),
           "eta_over_eps4": {"h": fl(eta_h / e4), "W": fl(eta_W / e4)}, "n_coords": n, "float_feasibility": fres}
    if os.environ.get("S_RI1Y_FULLONLY"):
        src = os.environ["S_RI1Y_FULLONLY"]
        results = []
        for line in open(src):
            if '"ub_ldl_certified_pd": true' in line and '"delta"' in line:
                r_ = json.loads(line)
                r_["certification_from_log"] = src
                results.append(r_)
        s_list = []
    if os.environ.get("S_RI1Y_FLOAT") == "1":
        res["wall_s"] = time.time() - t0
        json.dump(res, open(out, "w"), indent=1)
        return
    # ---- interval cells on [0, pi/2] ----
    hq = (iv.pi / 2) / NQ
    F4 = 4 * a * a * E5
    pre = []
    for i in range(NQ if s_list else 0):
        th = iv.mpf([lo(hq * i), hi(hq * (i + 1))])
        cs, sn, c2, s2 = iv.cos(th), iv.sin(th), iv.cos(2 * th), iv.sin(2 * th)
        ag, ah = -2 * a * E5 * cs, 2 * a * sn
        bc, bs = bB * cs, bB * sn
        wg, wh = a * (rP - E5) - a * (rP + E5) * c2, a * kap * s2
        wgd, whd = 2 * a * (rP + E5) * s2, 2 * a * kap * c2
        G2 = 2 * a * a * ((E5 ** 2 + 1) + (E5 ** 2 - 1) * c2)
        A2t1 = 2 * a * a * (1 - E5 ** 2) * s2
        T = [[ag, None, G2 * ah, None], [ah, None, -G2 * ag, None], [None, ag, -F4 * ag, ah], [None, ah, -F4 * ah, -ag]]
        c1t1, c1t3 = wg * ag + wh * ah, G2 * (wg * ah - wh * ag)
        dots = [("A", [G2, None, None, None]), ("A", [A2t1, G2, None, None]),
                ("B", [bc * ah, None, -G2 * ag * bc, None]), ("B", [bs * ah, -bc * ah, -G2 * ag * bs + F4 * ah * bc, bc * ag]),
                ("C", [c1t1, None, c1t3, None]),
                ("C", [wgd * ag + whd * ah, c1t1, G2 * (wgd * ah - whd * ag) - F4 * c1t1, wg * ah - wh * ag])]
        if TRIGX:
            ta, tb = hq * i, hq * (i + 1)
            cj = [(tb - ta) if nn == 0 else (iv.sin(nn * tb) - iv.sin(nn * ta)) / nn for nn in nlist]
            sj = [iv.mpf(0) if nn == 0 else (iv.cos(nn * ta) - iv.cos(nn * tb)) / nn for nn in nlist]
        else:
            cj = [iv.cos(nn * th) for nn in nlist]
            sj = [iv.sin(nn * th) for nn in nlist]
        pre.append((T, dots, cj, sj))
    print(json.dumps({"cells_quarter": NQ, "wall_s": time.time() - t0}), flush=True)
    if not os.environ.get("S_RI1Y_FULLONLY"):
        results = []
    wq = hq * 2 / iv.pi
    w2pi = 2 / iv.pi
    zero = iv.mpf(0)
    for s_ in s_list:
        sig = (iv.mpf(s_) * e2) ** 2 + eta_W
        Dv = [sig, sig + eta_h, sig, sig + eta_h]
        acc = {nn: {pq: zero for pq in EVEN + ODD} for nn in nlist}
        okN = True
        for (T, dots, cj, sj) in pre:
            NT = [[zero] * 4 for _ in range(4)]
            for wkey, d in dots:
                w = wts[wkey]
                for p in range(4):
                    if d[p] is None:
                        continue
                    for q in range(p, 4):
                        if d[q] is not None:
                            NT[p][q] = NT[p][q] + w * d[p] * d[q]
            Dt = [[zero] * 4 for _ in range(4)]
            for ii in range(4):
                for p in range(4):
                    if T[ii][p] is None:
                        continue
                    for q in range(p, 4):
                        if T[ii][q] is not None:
                            Dt[p][q] = Dt[p][q] + Dv[ii] * T[ii][p] * T[ii][q]
            CB = zero
            for x1 in range(2, 6):
                for x2 in range(x1 + 1, 6):
                    (k1, d1), (k2, d2) = dots[x1], dots[x2]
                    m1 = (d1[2] if d1[2] is not None else zero) * (d2[3] if d2[3] is not None else zero) \
                        - (d1[3] if d1[3] is not None else zero) * (d2[2] if d2[2] is not None else zero)
                    CB = CB + wts[k1] * wts[k2] * m1 ** 2
            P00, P01, P11 = NT[0][0] - Dt[0][0], NT[0][1] - Dt[0][1], NT[1][1] - Dt[1][1]
            detP = P00 * P11 - P01 ** 2
            if lo(P00) <= 0 or lo(detP) <= 0:
                okN = False
                break
            Pi = [[P11 / detP, -P01 / detP], [-P01 / detP, P00 / detP]]
            Bc = [[NT[p][q] - Dt[p][q] for q in (2, 3)] for p in (0, 1)]
            X = [[Pi[p][0] * Bc[0][q] + Pi[p][1] * Bc[1][q] for q in range(2)] for p in range(2)]
            corr = [[Bc[0][p] * X[0][q] + Bc[1][p] * X[1][q] for q in range(2)] for p in range(2)]
            E00, E01, E11 = Dt[2][2] + corr[0][0], Dt[2][3] + corr[0][1], Dt[3][3] + corr[1][1]
            M00, M01, M11 = NT[2][2], NT[2][3], NT[3][3]
            detS = CB - (M00 * E11 + M11 * E00 - 2 * M01 * E01) + (E00 * E11 - E01 ** 2)
            S00, S01, S11 = M00 - E00, M01 - E01, M11 - E11
            if lo(S00) <= 0 or lo(detS) <= 0:
                okN = False
                break
            Si = [[S11 / detS, -S01 / detS], [-S01 / detS, S00 / detS]]
            XS = [[X[p][0] * Si[0][q] + X[p][1] * Si[1][q] for q in range(2)] for p in range(2)]
            NTi = [[zero] * 4 for _ in range(4)]
            for p in range(2):
                for q in range(2):
                    NTi[p][q] = Pi[p][q] + XS[p][0] * X[q][0] + XS[p][1] * X[q][1]
                    NTi[p][2 + q] = -XS[p][q]
                    NTi[2 + q][p] = -XS[p][q]
                    NTi[2 + p][2 + q] = Si[p][q]
            TN = [[zero] * 4 for _ in range(4)]
            for ii in range(4):
                for q in range(4):
                    tot = zero
                    for p in range(4):
                        if T[ii][p] is not None:
                            tot = tot + T[ii][p] * NTi[p][q]
                    TN[ii][q] = tot
            for (ii, jj) in EVEN + ODD:
                tot = zero
                for q in range(4):
                    if T[jj][q] is not None:
                        tot = tot + TN[ii][q] * T[jj][q]
                trig = cj if (ii, jj) in EVEN else sj
                if TRIGX:
                    fm = iv.mpf(tot.mid)
                    fr = iv.mpf([-hi(abs(tot - fm)), hi(abs(tot - fm))]) * hq
                    for t_, nn in enumerate(nlist):
                        acc[nn][(ii, jj)] = acc[nn][(ii, jj)] + w2pi * (fm * trig[t_] + fr)
                else:
                    for t_, nn in enumerate(nlist):
                        acc[nn][(ii, jj)] = acc[nn][(ii, jj)] + wq * tot * trig[t_]
        if not okN:
            results.append({"s_over_eps2": s_, "N_positive_certified": False})
            print(json.dumps(results[-1]), flush=True)
            continue

        def Nhat(d):
            if d % 2:
                return None
            ad, sgn = abs(d), (1 if d >= 0 else -1)
            Mx = [[Z] * 4 for _ in range(4)]
            for (ii, jj) in EVEN:
                Mx[ii][jj] = Mx[jj][ii] = R_(acc[ad][(ii, jj)])
            for (ii, jj) in ODD:
                Mx[ii][jj] = Mx[jj][ii] = I_(-sgn * acc[ad][(ii, jj)])
            return Mx

        NH = {d: Nhat(d) for d in range(-nmax, nmax + 1, 2)}
        allp = sorted(set(p for y in ys for p in y))
        V = []
        for yb in ys:
            Vb = {}
            for p in allp:
                vec = [Z] * 4
                for q, yq in yb.items():
                    Mx = NH[p - q]
                    for c_ in range(4):
                        for d_ in range(4):
                            vec[c_] = cadd(vec[c_], cmul(Mx[c_][d_], yq[d_]))
                Vb[p] = vec
            V.append(Vb)
        m2 = 2 * n
        G = [[Z] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(i, m2):
                tot = Z
                for p, yp in ys[i].items():
                    for c_ in range(4):
                        tot = cadd(tot, cmul(cconj(yp[c_]), V[j][p][c_]))
                G[i][j] = tot
        for i in range(m2):
            for j in range(i):
                G[i][j] = cconj(G[j][i])
        # Upper-bound test: E = Gamma - mid(Gamma) satisfies v* E v <= sum_i r_i |v_i|^2 with r_i = sum_j |E_ij|, so
        # Gamma <= Gu := mid(Gamma) + diag(r) (point matrix), and Gu + Gu Lambda Gu > 0 suffices (Gu >= Gamma >= 0).
        dsu = [iv.mpf(1) / iv.sqrt(iv.mpf(fl(G[i][i][0]))) for i in range(m2)]
        dsu = [iv.mpf(fl(x)) for x in dsu]
        Gm, Rr = [[None] * m2 for _ in range(m2)], [[None] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                re_, im_ = dsu[i] * dsu[j] * G[i][j][0], dsu[i] * dsu[j] * G[i][j][1]
                mr, mi = mpf(re_.mid), (mpf(0) if i == j else mpf(im_.mid))
                imr, imi = iv.mpf(mr), iv.mpf(mi)
                rr = max(hi(re_ - imr), hi(imr - re_))
                ri = max(hi(im_ - imi), hi(imi - im_))
                Gm[i][j] = (mr, mi)
                Rr[i][j] = hi(iv.sqrt(iv.mpf(rr) ** 2 + iv.mpf(ri) ** 2))
        rsum = [hi(sum(iv.mpf(Rr[i][j]) for j in range(m2))) for i in range(m2)]
        Gu = [[(iv.mpf(Gm[i][j][0]) + (iv.mpf(rsum[i]) if i == j else 0), iv.mpf(Gm[i][j][1])) for j in range(m2)] for i in range(m2)]
        Lu = [[Z] * m2 for _ in range(m2)]
        for i in range(n):
            for j in range(n):
                Lu[i][j] = cscale(1 / (dsu[i] * dsu[j]), FF[i][j])
            Lu[i][n + i] = (1 / (dsu[i] * dsu[n + i]), iv.mpf(0))
            Lu[n + i][i] = (1 / (dsu[i] * dsu[n + i]), iv.mpf(0))
        GLu = [[Z] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                tot = Z
                for c_ in range(m2):
                    if Lu[c_][j] is not Z:
                        tot = cadd(tot, cmul(Gu[i][c_], Lu[c_][j]))
                GLu[i][j] = tot
        Hu = [[None] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                tot = Gu[i][j]
                for c_ in range(m2):
                    tot = cadd(tot, cmul(GLu[i][c_], Gu[c_][j]))
                Hu[i][j] = tot
        piv_u, ok_u = ldl_pivots(Hu, list(range(m2)))
        Hum = np.array([[cm(Hu[i][j]) for j in range(m2)] for i in range(m2)])
        ub = {"ub_ldl_certified_pd": ok_u, "ub_ldl_pivot_lower_min": min(float(mpf(p_.a)) for p_ in piv_u), "ub_ldl_npivots": len(piv_u),
              "ub_info_eig_min_midpoint": float(np.linalg.eigvalsh((Hum + Hum.conj().T) / 2)[0]),
              "gershgorin_shift_scaled_max": float(max(rsum)), "gershgorin_shift_scaled_mean": float(sum(rsum) / m2),
              "Gamma_scaled_radius_max": float(max(max(r) for r in Rr))}
        if s_ in FLOATG:
            # consistency check (numerically observed): the independent float Gamma (full-circle inverse and FFT, no
            # Row-A basis, no symmetry reduction) should lie inside the interval enclosure, up to float error
            Gf = FLOATG[s_]
            exc, tot_in = -1e300, 0
            for i in range(m2):
                for j in range(m2):
                    gf = complex(Gf[i, j]) * fl(dsu[i]) * fl(dsu[j])
                    dev = abs(gf - complex(float(Gm[i][j][0]), float(Gm[i][j][1])))
                    exc = max(exc, dev - float(Rr[i][j]) - 1e-6 * max(1.0, abs(gf)))
                    tot_in += dev <= float(Rr[i][j]) + 1e-6 * max(1.0, abs(gf))
            ub.update({"float_Gamma_inside_enclosure_fraction": tot_in / m2 ** 2, "float_Gamma_max_excess_scaled": exc})
            if os.environ.get("S_RI1Y_DUMP"):
                json.dump({"dsu": [fl(x) for x in dsu], "rsum": [float(x) for x in rsum],
                           "Gm_re": [[float(Gm[i][j][0]) for j in range(m2)] for i in range(m2)],
                           "Gm_im": [[float(Gm[i][j][1]) for j in range(m2)] for i in range(m2)],
                           "R": [[float(Rr[i][j]) for j in range(m2)] for i in range(m2)],
                           "Gfloat_scaled_re": [[float((Gf[i, j] * fl(dsu[i]) * fl(dsu[j])).real) for j in range(m2)] for i in range(m2)],
                           "Gfloat_scaled_im": [[float((Gf[i, j] * fl(dsu[i]) * fl(dsu[j])).imag) for j in range(m2)] for i in range(m2)]},
                          open(os.environ["S_RI1Y_DUMP"], "w"))
        print(json.dumps({"s_over_eps2": s_, **ub, "wall_s": time.time() - t0}), flush=True)
        # Gamma <= Gamma~ = Gamma + delta diag(mid Gamma) gives Gamma~^{-1} <= Gamma^{-1} on the range, so
        # Gamma~ + Gamma~ Lambda Gamma~ > 0 suffices (removes the near-null directions of Gamma that Lambda cannot use)
        dl_ = delta.get(s_, delta.get("all"))
        for i in range(m2):
            G[i][i] = cadd(G[i][i], R_(iv.mpf(dl_) * iv.mpf(fl(G[i][i][0]))))
        Lam = [[Z] * m2 for _ in range(m2)]
        for i in range(n):
            for j in range(n):
                Lam[i][j] = FF[i][j]
            Lam[i][n + i] = ONE
            Lam[n + i][i] = ONE
        GL = [[Z] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                tot = Z
                for c_ in range(m2):
                    if Lam[c_][j] is not Z:
                        tot = cadd(tot, cmul(G[i][c_], Lam[c_][j]))
                GL[i][j] = tot
        H = [[None] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                tot = G[i][j]
                for c_ in range(m2):
                    tot = cadd(tot, cmul(GL[i][c_], G[c_][j]))
                H[i][j] = tot
        dsc = [1 / math.sqrt(fl(G[i][i][0])) for i in range(m2)]
        Sc = [[cscale(iv.mpf(dsc[i]) * iv.mpf(dsc[j]), H[i][j]) for j in range(m2)] for i in range(m2)]
        piv, ok = ldl_pivots(Sc, list(range(m2)))
        Hm = np.array([[cm(Sc[i][j]) for j in range(m2)] for i in range(m2)])
        Hm = (Hm + Hm.conj().T) / 2
        res_s = {"s_over_eps2": s_, "N_positive_certified": True, **ub, "delta": dl_, "ldl_certified_pd": ok,
                 "ldl_pivot_lower_min": min(float(mpf(p_.a)) for p_ in piv), "ldl_npivots": len(piv),
                 "info_eig_min_scaled_midpoint": float(np.linalg.eigvalsh(Hm)[0]),
                 "max_halfwidth_scaled": max(float(mpf(Sc[i][j][q].delta)) / 2 for i in range(m2) for j in range(m2) for q in (0, 1)),
                 "wall_s": time.time() - t0}
        results.append(res_s)
        print(json.dumps(res_s), flush=True)
    # ---- full map at order 1 (elimination constants as in s_ri1.py) ----
    sa = json.load(open(sa1))
    row1 = [r for r in sa["rows"] if r["eps0"] == eps_s][0]
    M1, rho2 = iv.mpf(row1["M_upper"]), iv.mpf(row1["R2_norm_upper"])
    gam = iv.mpf(HB.GAMMA)
    sq = iv.sqrt(1 + E5 ** 2)
    al1 = 2 * a * E5 + 2 * a * sq * (iv.sqrt(iv.mpf(5)) - iv.sqrt(iv.mpf(2))) / iv.sqrt(iv.mpf(2))
    al2 = 2 * a * E5 * (iv.mpf(1) / 2 + iv.sqrt(iv.mpf(10)) / iv.sqrt(iv.mpf(2)) / 2)
    mags = {}
    for b in ("Pg", "Ph", "Qg", "Qh"):
        lowm = max(hi(abs(low[(k, m)]["v"][b]) * om(m) / om(k)) for (k, m) in low)
        v0b = {"Pg": c0, "Ph": C * abs(p1c) / 2, "Qg": iv.mpf(0), "Qh": E5 * iv.sqrt(a) * Ival / 2}[b]
        highm = hi((v0b + er["entry"][b]) * (1 + 1 / iv.mpf(K1 - 1)))
        mags[b] = max(lowm, highm)
    nu = iv.sqrt(sum((2 * iv.mpf(x)) ** 2 for x in mags.values()))
    for r_ in results:
        if r_.get("ldl_certified_pd") or r_.get("ub_ldl_certified_pd"):
            sig_ = iv.mpf(r_["s_over_eps2"]) * e2
            den = 1 - e2 * rho2 / gam
            kap_o, lam_o, beta = e * nu / den, (1 / gam) / den, e * al1 / gam
            C2 = rho2 + al2 + beta * rho2
            A1 = 1 + beta + e2 * C2 * lam_o
            sp = sig_ - e2 * C2 * kap_o
            sg_ = sp / ((1 + kap_o) * A1 + sp * lam_o)
            fullf = iv.mpf(lo(sg_)) - M1 * e ** 3
            r_["full_map_order1_floor_over_eps2"] = dn(fullf / e2)
            r_["elimination"] = {"nu1_upper": upf(nu), "alpha1_upper": upf(al1), "alpha2_upper": upf(al2), "rho2_1": upf(rho2),
                                 "M1": upf(M1), "loss_over_eps2": upf(C2 * kap_o)}
    res.update({"results": results, "ncell_quarter": NQ, "exact_trig_cell_integrals": TRIGX, "nu1_mags": {b: float(x) for b, x in mags.items()}, "wall_s": time.time() - t0,
                "label": "interval-certified (RI at order 1 in the (y, y') form, low modes exact, LDL* decision); see docstring"})
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), [float(x) for x in sys.argv[5:]])
