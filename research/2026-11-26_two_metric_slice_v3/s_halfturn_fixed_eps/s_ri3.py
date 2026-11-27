"""Route S, wave D: the order-3 floor of Eff'^(3) = Omega^3 Eff' Omega^{-3} (Omega = <k> mode by mode) on ALL even
inputs, by the inequality (RI) in x-coordinates with the even modes |k| < K1 kept exactly, augmented on the even modes
|k| <= K_r for the band-split elimination (s_elim3.py).

High band |k| >= K1: s_hiband1.py at order 3 (weight ratio cubed; Schur: |(<m>/<k>)^3 - 1| <= (1 + |m-k|/K1)^3 - 1).
Rows B and C absorb their commutators into e_rho, e_W. Row A's high-band commutator C (||C x_>|| <= c_A ||x_>||) only
reaches the outputs |m| >= K1 - 1. With a = A x + F_A x_< (A the order-0 symbol, F_A the exact low-mode deviation of
the order-3 Row A) and P_far the outputs |m| < K1 - 1, P_far A x_> = 0, so
  ||A3 x||^2 = ||P_far a||^2 + ||P_near a + C x_>||^2
            >= (1 - tau_A) ||a||^2 + tau_A ||P_far A3 x_<||^2 - (1/tau_A - 1) c_A^2 ||x_>||^2.
The middle term is a PSD form in the low coordinates. It is added to F*F, which keeps Row A in the low block (the
wave-C obstruction of s_ri1.py). Rows B and C have the same structure (their high-band deviations and their symbols
of high inputs reach only the outputs |m| >= K1 - 1 for rho and |m| >= K1 - 2 for W), so their tau-splits give the
PSD terms tau/2 ||P_far rho3 x_<||^2 and tau' ||P_far W3 x_<||^2 as well (S_RI3_FARBC=1, default). With Pi' the projection onto the even coordinates |k| <= K_r:
  ||Eff'^(3) x||^2 - s^2 ||x||^2 - mu^2 ||Pi' x||^2 >= <x, M_N x> + z* Lambda z,
  Lambda = [[F*F + eps^2 tau_A G_far - mu^2 Pi', I], [I, 0]],  z = Y x,  N = Q - eta_h e_h e_h^T - (s^2 + eta_W + eta_A) I,
and the right side is >= 0 if Gu + Gu Lambda Gu > 0 for a Hermitian Gu >= Gamma = Y M_N^{-1} Y* (wave C, DERIVATION
12.1). Gamma: interval Fourier coefficients of N^{-1} (quarter period, symmetries; exact trigonometric cell integrals)
against the exact trigonometric y's. Gu = mid(Gamma) + diag(row sums of the radius) after diagonal scaling. Gu + Gu
Lambda Gu is formed in floating point with a rigorous a priori error bound (|fl(AB) - AB| <= 2 gamma_{n+2} |A||B| for
complex products, plus the radius of Lambda), and its positivity is decided by the interval LDL* pivot test. A float
Gamma (full-circle inverse of N and FFT) is compared with the enclosure as a control.

usage: python -B s_ri3.py OUT.json EPS K1 K_r s:mu [s:mu ...]     (low fields from S_RI3_LOWCACHE=path1,path2,...)
"""
import json
import math
import os
import sys
import time

import mpmath
import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
import s_hiband1 as H1  # noqa: E402
from s_ri import cadd, cmul, cconj, cscale, Z  # noqa: E402
from s_ri1 import R_, I_, padd, polymul, inner  # noqa: E402
from s_ri_ldl import ldl_pivots  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

SO = 3
A, C, E5 = HB.A, HB.C, HB.E5
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf
NQ = int(os.environ.get("S_RI3_NCELL", "24000"))
FARBC = os.environ.get("S_RI3_FARBC", "1") == "1"
ONE = (iv.mpf(1), iv.mpf(0))
U53 = 2.0 ** -53


def fl(x):
    return float(mpf(iv.mpf(x).mid))


def cm(c):
    return complex(fl(c[0]), fl(c[1]))


def dec(t):
    return iv.mpf([mpmath.ldexp(mpf(t[0][0]), t[0][1]), mpmath.ldexp(mpf(t[1][0]), t[1][1])])


def load_low(paths):
    low = {}
    for p in paths:
        for key, r in json.load(open(p)).items():
            k, m = (int(z) for z in key.split(","))
            low[(k, m)] = {"rho_im": dec(r["rho_im"]), "v": {b: dec(r["v"][b]) for b in r["v"]}}
    return low


def hb_errors(K1, K_):
    er = HB.errors(K1, K_)
    Kk = iv.mpf(K1)
    sq = iv.sqrt(1 + E5 ** 2)
    d1 = (1 + 1 / Kk) ** SO - 1
    d1m = (1 + 1 / (Kk - 1)) ** SO - 1
    d2 = (1 + 2 / Kk) ** SO - 1
    g1 = (1 + 1 / Kk) ** SO
    cA = 2 * A * sq * d1
    cA1 = 2 * A * sq * d1m
    erho = g1 * er["e_rho"] + 2 * iv.sqrt(A * C) * abs(K_["p1c"]) * d1
    eW = (2 * A * E5 + cA1) * g1 * er["dv"] + A * d2 * iv.sqrt((K_["rhoP"] + E5) ** 2 + K_["kap"] ** 2)
    return er, cA, erho, eW


def choose_taus(arr, eps, cAh, erh, eWh):
    best = (-1.0, None)
    for ea in np.arange(1.0, 10.01, 0.25):
        for eb in np.arange(1.0, 8.01, 0.25):
            for taup in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
                tA, tau = 1 - 10 ** -ea, 1 - 10 ** -eb
                eta_h = eps ** 2 * (1 / tau - 1) * erh ** 2 / 2
                eta_rest = eps ** 4 * (1 / taup - 1) * eWh ** 2 + eps ** 2 * (1 / tA - 1) * cAh ** 2
                v = H1.floor_float(arr, eps, tA, tau, taup, eta_h, eta_rest)
                if v > best[0]:
                    best = (v, (float(tA), float(tau), float(taup)))
    return best


def gam(n):
    g = (n + 2) * U53
    return g / (1 - g)


def float_gamma(ys, allp, m2, eps, taus, consts, sigf, ehf):
    """independent floating-point Gamma: full-circle inverse of the 2 x 2 N and FFT (no symmetry reduction)"""
    tA, tau, taup = taus
    af, Ef, rPf, kf, bf = consts
    M = 16384
    th_ = 2 * np.pi * np.arange(M) / M
    csf, snf, c2f, s2f = np.cos(th_), np.sin(th_), np.cos(2 * th_), np.sin(2 * th_)
    e2f, e4f = eps ** 2, eps ** 4
    tA1f, t1f, t2f = 1 - tA, 1 - tau, 1 - taup
    agf, ahf, bhf = -2 * af * Ef * csf, 2 * af * snf, bf * csf
    wgf, whf = af * (rPf - Ef) - af * (rPf + Ef) * c2f, af * kf * s2f
    n11 = e2f * tA1f * agf ** 2 + e4f * t2f * wgf ** 2 - sigf
    n22 = e2f * (tA1f * ahf ** 2 + t1f * bhf ** 2) + e4f * t2f * whf ** 2 - ehf - sigf
    n12 = e2f * tA1f * agf * ahf + e4f * t2f * wgf * whf
    dt = n11 * n22 - n12 ** 2
    lmn = (n11 + n22 - np.sqrt((n11 - n22) ** 2 + 4 * n12 ** 2)) / 2
    lmx = (n11 + n22 + np.sqrt((n11 - n22) ** 2 + 4 * n12 ** 2)) / 2
    nmin = float(np.min(lmn))
    float_gamma.cond = float(np.max(lmx / lmn))
    Fg, Fh, Fx = np.fft.fft(n22 / dt) / M, np.fft.fft(n11 / dt) / M, np.fft.fft(-n12 / dt) / M
    mx = max(abs(p) for p in allp)
    nm = 2 * mx + 1
    Yf = np.zeros((m2, nm * 2), complex)
    for i, y in enumerate(ys):
        for p, (yg_, yh_) in y.items():
            Yf[i, (p + mx) * 2] = cm(yg_)
            Yf[i, (p + mx) * 2 + 1] = cm(yh_)
    BT = np.zeros((nm * 2, nm * 2), complex)
    for p in range(-mx, mx + 1):
        for q in range(-mx, mx + 1):
            d = (p - q) % M
            BT[(p + mx) * 2:(p + mx) * 2 + 2, (q + mx) * 2:(q + mx) * 2 + 2] = [[Fg[d], Fx[d]], [Fx[d], Fh[d]]]
    return Yf.conj() @ BT @ Yf.T, nmin


def main(out, eps_s, K1, KR, specs):
    t0 = time.time()
    eps = float(eps_s)
    e = iv.mpf(eps_s)
    e2, e4 = e ** 2, e ** 4
    K_ = HB.constants()
    c0, p1c, Ival, rP, kap, bB = K_["c0"], K_["p1c"], K_["I"], K_["rhoP"], K_["kap"], K_["betaB"]
    a = A
    cells, arr = HB.cell_data(K_)
    er, cA, erho, eW = hb_errors(K1, K_)
    cAh, erh, eWh = float(hi(cA)), float(hi(erho)), float(hi(eW))
    bestf, taus = choose_taus(arr, eps, cAh, erh, eWh)
    tA, tau, taup = taus
    if os.environ.get("S_RI3_TAUS"):
        tA, tau, taup = (float(x) for x in os.environ["S_RI3_TAUS"].split(","))
    eta_h = e2 * (1 / iv.mpf(tau) - 1) * iv.mpf(erh) ** 2 / 2
    eta_W = e4 * (1 / iv.mpf(taup) - 1) * iv.mpf(eWh) ** 2
    eta_A = e2 * (1 / iv.mpf(tA) - 1) * iv.mpf(cAh) ** 2
    s_hi = H1.floor_rig(cells, eps_s, tA, tau, taup, eta_h, eta_W + eta_A)
    hi_row = {"K1": K1, "c_A_upper": upf(cA), "e_rho_upper": upf(erho), "e_W_upper": upf(eW), "taus": [tA, tau, taup],
              "float_floor_over_eps2": math.sqrt(max(bestf, 0)) / eps ** 2,
              "high_band_order3_floor_over_eps2": dn(s_hi / e2) if s_hi is not None else None, "wall_s": time.time() - t0}
    print(json.dumps(hi_row), flush=True)
    t1_, t2_, tA1 = 1 - iv.mpf(tau), 1 - iv.mpf(taup), 1 - iv.mpf(tA)
    # S_RI3_SPLITAB = "t_A,t_B": the low deviations of Rows A and B are split off,
    # (1 - tau_r)||row_r x + F_r x_<||^2 >= (1 - tau_r)[(1 - t_r)||row_r x||^2 - (1/t_r - 1)||F_r x_<||^2],
    # so they leave no cross functionals; the far-output terms carry Rows A and B in the low block
    SPL = os.environ.get("S_RI3_SPLITAB")
    tsA, tsB = (float(x) for x in SPL.split(",")) if SPL else (0.0, 0.0)
    tA1N, t1N = tA1 * (1 - iv.mpf(tsA)), t1_ * (1 - iv.mpf(tsB))
    low = load_low(os.environ["S_RI3_LOWCACHE"].split(","))
    ks = list(range(-(K1 - 2), K1 - 1, 2))
    for k in ks:
        for m in (k + 1, k - 1):
            assert (k, m) in low, (k, m)
    om = lambda q: iv.sqrt(1 + iv.mpf(q) ** 2)
    sq_ac = iv.sqrt(a * C)
    raP = lambda sgn: I_(-a) if sgn == 1 else I_(a)
    raQ = R_(-a * E5)
    aG = {1: R_(-a * E5), -1: R_(-a * E5)}
    aH = {1: I_(-a), -1: I_(a)}
    wG = {0: R_(a * (rP - E5)), 2: R_(-a * (rP + E5) / 2), -2: R_(-a * (rP + E5) / 2)}
    wH = {2: I_(-a * kap / 2), -2: I_(a * kap / 2)}
    rhoS = {1: I_(-sq_ac * p1c), -1: I_(sq_ac * p1c)}
    coords = [(k, cpt) for k in ks for cpt in ("g", "h")]
    n = len(coords)
    dA, dRho, dW, A3f, B3f, W3f = [], [], [], [], [], []
    for (k, cpt) in coords:
        sk = (-1) ** (abs(k) // 2)
        wk = om(k)
        dAj, dRj, Wj, W0j, A3j, B3j = {}, {}, {}, {}, {}, {}
        for m in (k + 1, k - 1):
            sg = 1 if m == k + 1 else -1
            r = low[(k, m)]
            ratio = (om(m) / wk) ** SO
            entry = raQ if cpt == "g" else raP(sg)
            padd(dAj, m, cscale(ratio - 1, entry))
            if abs(m) < K1 - 1:
                padd(A3j, m, cscale(ratio, entry))
            if cpt == "h":
                rho = I_(r["rho_im"])
                rho0 = I_(-sg * sq_ac * p1c * sk)
                padd(dRj, m, cadd(cscale(ratio, rho), cscale(iv.mpf(-1), rho0)))
                if abs(m) < K1 - 1:
                    padd(B3j, m, cscale(ratio, rho))
            v = r["v"]
            if cpt == "g":
                vP, vQ = I_(v["Pg"]), R_(v["Qg"])
                vP0, vQ0 = I_(sg * c0), Z
            else:
                vP, vQ = R_(v["Ph"]), I_(v["Qh"])
                vP0, vQ0 = R_(-C * p1c / 2), I_(-sg * E5 * iv.sqrt(a) * Ival / 2)
            for sg2 in (1, -1):
                m2 = m + sg2
                padd(Wj, m2, cscale(iv.mpf(-1), cadd(cmul(raP(sg2), vP), cmul(raQ, vQ))))
                padd(W0j, m2, cscale(iv.mpf(-1), cadd(cmul(raP(sg2), vP0), cmul(raQ, vQ0))))
        if cpt == "g":
            for mm, cf in ((k, -a * E5), (k + 2, -a * E5 / 2), (k - 2, -a * E5 / 2)):
                padd(Wj, mm, R_(cf))
                padd(W0j, mm, R_(cf))
        dWj, W3j = {}, {}
        for mm in set(Wj) | set(W0j):
            padd(dWj, mm, cadd(cscale((om(mm) / wk) ** SO, Wj.get(mm, Z)), cscale(iv.mpf(-1), W0j.get(mm, Z))))
            if abs(mm) < K1 - 2 and mm in Wj:
                padd(W3j, mm, cscale((om(mm) / wk) ** SO, Wj[mm]))
        dA.append(dAj)
        dRho.append(dRj)
        dW.append(dWj)
        A3f.append(A3j)
        B3f.append(B3j)
        W3f.append(W3j)
    FF0 = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if SPL:
                cAB = cadd(cscale(-e2 * tA1 * (1 / iv.mpf(tsA) - 1), inner(dA[i], dA[j])),
                           cscale(-e2 * t1_ / 2 * (1 / iv.mpf(tsB) - 1), inner(dRho[i], dRho[j])))
            else:
                cAB = cadd(cscale(e2 * tA1, inner(dA[i], dA[j])), cscale(e2 * t1_ / 2, inner(dRho[i], dRho[j])))
            FF0[i][j] = cadd(cadd(cAB, cscale(e4 * t2_, inner(dW[i], dW[j]))), cscale(e2 * iv.mpf(tA), inner(A3f[i], A3f[j])))
            if FARBC:
                FF0[i][j] = cadd(FF0[i][j], cadd(cscale(e2 * iv.mpf(tau) / 2, inner(B3f[i], B3f[j])),
                                                 cscale(e4 * iv.mpf(taup), inner(W3f[i], W3f[j]))))
    aug = [abs(k) <= KR for (k, cpt) in coords]
    ys = []
    for (k, cpt) in coords:
        ys.append({k: (ONE, Z) if cpt == "g" else (Z, ONE)})
    for j in range(n):
        yg, yh = {}, {}
        if not SPL:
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
    allp = sorted(set(p for y in ys for p in y))
    nmax = max(allp) - min(allp)
    nlist = list(range(0, nmax + 1, 2))
    m2 = 2 * n
    print(json.dumps({"n_coords": n, "Gamma_dim": m2, "max_fourier_order": nmax, "aug_coords": sum(aug), "wall_s": time.time() - t0}), flush=True)
    # ---- order-3 elimination constants ----
    sqv = iv.sqrt(1 + E5 ** 2)
    c1, c2 = (iv.mpf(5) / 2) ** (iv.mpf(SO) / 2), iv.mpf(5) ** (iv.mpf(SO) / 2)
    al1 = 2 * a * E5 + 2 * a * sqv * (c1 - 1)
    al2 = 2 * a * E5 * (iv.mpf(1) / 2 + c2 / 2)
    mags = {}
    for b in ("Pg", "Ph", "Qg", "Qh"):
        lowm = max(hi(abs(low[(k, m)]["v"][b]) * (om(m) / om(k)) ** SO) for k in ks for m in (k + 1, k - 1))
        v0b = {"Pg": c0, "Ph": C * abs(p1c) / 2, "Qg": iv.mpf(0), "Qh": E5 * iv.sqrt(a) * Ival / 2}[b]
        highm = hi((v0b + er["entry"][b]) * (1 + 1 / iv.mpf(K1 - 1)) ** SO)
        mags[b] = max(lowm, highm)
    nu = iv.sqrt(sum((2 * iv.mpf(x)) ** 2 for x in mags.values()))
    elim = {"nu3_upper": upf(nu), "alpha1_upper": upf(al1), "alpha2_upper": upf(al2), "gamma_lower": HB.GAMMA,
            "nu3_mags": {b: float(x) for b, x in mags.items()}}
    print(json.dumps(elim), flush=True)
    # ---- float feasibility (diagnostic, not a bound) ----
    FG = {}
    consts = (fl(a), fl(E5), fl(rP), fl(kap), fl(bB))
    for spec in specs:
        s_, mu_ = (float(x) for x in spec.split(":"))
        sigf = fl((iv.mpf(s_) * e2) ** 2 + eta_W + eta_A)
        Gf, nmin = float_gamma(ys, allp, m2, eps, (1 - fl(tA1N), 1 - fl(t1N), taup), consts, sigf, fl(eta_h))
        FG[spec] = Gf
        dsc = 1 / np.sqrt(Gf.diagonal().real)
        Gs = Gf * dsc[:, None] * dsc[None, :]
        Gs = (Gs + Gs.conj().T) / 2
        Lf = np.zeros((m2, m2), complex)
        for i in range(n):
            for j in range(n):
                Lf[i, j] = cm(FF0[i][j]) - ((mu_ * eps ** 2) ** 2 if (i == j and aug[i]) else 0)
            Lf[i, n + i] = Lf[n + i, i] = 1
        Ls = Lf / dsc[:, None] / dsc[None, :]
        scan = {}
        for dl in (0.3, 1.0, 3.0, 10.0, 30.0):
            Gt = Gs + dl * np.eye(m2)
            Ht = Gt + Gt @ Ls @ Gt
            scan[str(dl)] = float(np.linalg.eigvalsh((Ht + Ht.conj().T) / 2)[0])
        print(json.dumps({"spec": spec, "float_N_min_eig_over_eps4": nmin / eps ** 4, "float_N_cond_max": float_gamma.cond, "float_shift_scan_eigmin": scan,
                          "wall_s": time.time() - t0}), flush=True)
    if os.environ.get("S_RI3_FLOAT") == "1":
        return
    # ---- theta cells (quarter period) with exact trigonometric cell integrals ----
    hq = (iv.pi / 2) / NQ
    pre = []
    for i in range(NQ):
        ta, tb = hq * i, hq * (i + 1)
        th = iv.mpf([lo(ta), hi(tb)])
        cs, sn = iv.cos(th), iv.sin(th)
        c2t = iv.cos(2 * th)
        ag, ah = -2 * a * E5 * cs, 2 * a * sn
        bh = bB * cs
        wg = a * (rP - E5) - a * (rP + E5) * c2t
        wh = a * kap * iv.sin(2 * th)
        cj = [(tb - ta) if nn == 0 else (iv.sin(nn * tb) - iv.sin(nn * ta)) / nn for nn in nlist]
        sj = [iv.mpf(0) if nn == 0 else (iv.cos(nn * ta) - iv.cos(nn * tb)) / nn for nn in nlist]
        pre.append((ag, ah, bh, wg, wh, cj, sj))
    print(json.dumps({"cells_quarter": NQ, "wall_s": time.time() - t0}), flush=True)
    w2pi = 2 / iv.pi
    results = []
    for spec in specs:
        s_, mu_ = (float(x) for x in spec.split(":"))
        sig = (iv.mpf(s_) * e2) ** 2 + eta_W + eta_A
        acc = {nn: [iv.mpf(0), iv.mpf(0), iv.mpf(0)] for nn in nlist}
        okN = True
        for (ag, ah, bh, wg, wh, cj, sj) in pre:
            qgg = e2 * tA1N * ag ** 2 + e4 * t2_ * wg ** 2
            qhh = e2 * (tA1N * ah ** 2 + t1N * bh ** 2) + e4 * t2_ * wh ** 2
            qgh = e2 * tA1N * ag * ah + e4 * t2_ * wg * wh
            detQ = e4 * tA1N * t1N * (ag * bh) ** 2 + e2 * e4 * tA1N * t2_ * (ag * wh - ah * wg) ** 2 + e2 * e4 * t1N * t2_ * (bh * wg) ** 2
            ngg, nhh = qgg - sig, qhh - eta_h - sig
            detN = detQ - eta_h * qgg - sig * (qgg + qhh - eta_h) + sig ** 2
            if lo(detN) <= 0 or lo(ngg) <= 0:
                okN = False
                break
            for q_, f in enumerate((nhh / detN, ngg / detN, -qgh / detN)):
                fm = iv.mpf(f.mid)
                rr = hi(abs(f - fm))
                fr = iv.mpf([-rr, rr]) * hq
                trig = sj if q_ == 2 else cj
                for t_, nn in enumerate(nlist):
                    acc[nn][q_] = acc[nn][q_] + w2pi * (fm * trig[t_] + fr)
        if not okN:
            results.append({"s_over_eps2": s_, "mu_over_eps2": mu_, "N_positive_certified": False})
            print(json.dumps(results[-1]), flush=True)
            continue

        def Nhat(d):
            if d % 2:
                return (Z, Z, Z)
            g_, h_, x_ = acc[abs(d)]
            sgn = 1 if d >= 0 else -1
            return (R_(g_), R_(h_), I_(-sgn * x_))

        NH = {d: Nhat(d) for d in range(-nmax, nmax + 1, 2)}
        V = []
        for yb in ys:
            Vb = {}
            for p in allp:
                vg, vh = Z, Z
                for q, (yg_q, yh_q) in yb.items():
                    ng, nh, ngh = NH[p - q]
                    vg = cadd(vg, cadd(cmul(ng, yg_q), cmul(ngh, yh_q)))
                    vh = cadd(vh, cadd(cmul(ngh, yg_q), cmul(nh, yh_q)))
                Vb[p] = (vg, vh)
            V.append(Vb)
        G = [[Z] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(i, m2):
                tot = Z
                for p, (yg_p, yh_p) in ys[i].items():
                    vg, vh = V[j][p]
                    tot = cadd(tot, cadd(cmul(cconj(yg_p), vg), cmul(cconj(yh_p), vh)))
                G[i][j] = tot
        for i in range(m2):
            for j in range(i):
                G[i][j] = cconj(G[j][i])
        t_g = time.time() - t0
        # ---- upper-bound test ----
        dsu = [iv.mpf(fl(iv.mpf(1) / iv.sqrt(iv.mpf(fl(G[i][i][0]))))) for i in range(m2)]
        Gm = np.zeros((m2, m2), complex)
        Rr = [[None] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                re_, im_ = dsu[i] * dsu[j] * G[i][j][0], dsu[i] * dsu[j] * G[i][j][1]
                mr = mpf(re_.mid)
                mi = mpf(0) if i == j else mpf(im_.mid)
                imr, imi = iv.mpf(mr), iv.mpf(mi)
                rr = max(hi(re_ - imr), hi(imr - re_))
                ri = max(hi(im_ - imi), hi(imi - im_))
                Gm[i, j] = complex(float(mr), float(mi))
                Rr[i][j] = iv.mpf(hi(iv.sqrt(iv.mpf(rr) ** 2 + iv.mpf(ri) ** 2)))
        rsum = [sum(Rr[i][j] for j in range(m2)) for i in range(m2)]
        Gu = Gm.copy()
        for i in range(m2):
            Gu[i, i] = complex(float(hi(iv.mpf(Gm[i, i].real) + rsum[i])), 0.0)
        Lm, Lr = np.zeros((m2, m2), complex), np.zeros((m2, m2))
        for i in range(n):
            for j in range(n):
                fij = FF0[i][j]
                if i == j and aug[i]:
                    fij = cadd(fij, R_(-(iv.mpf(mu_) * e2) ** 2))
                re_, im_ = fij[0] / (dsu[i] * dsu[j]), fij[1] / (dsu[i] * dsu[j])
                Lm[i, j] = complex(fl(re_), fl(im_))
                Lr[i, j] = float(hi(abs(re_ - iv.mpf(fl(re_))))) + float(hi(abs(im_ - iv.mpf(fl(im_)))))
            lij = 1 / (dsu[i] * dsu[n + i])
            for (p_, q_) in ((i, n + i), (n + i, i)):
                Lm[p_, q_] = complex(fl(lij), 0.0)
                Lr[p_, q_] = float(hi(abs(lij - iv.mpf(fl(lij)))))
        T = Gu @ Lm
        Hf = Gu + T @ Gu
        Hf = (Hf + Hf.conj().T) / 2
        aG_, aL, aT = np.abs(Gu), np.abs(Lm), np.abs(T)
        cg = 2 * gam(m2)
        Eb = cg * (aG_ @ aL @ aG_ + aT @ aG_) + aG_ @ Lr @ aG_ + 2 * U53 * np.abs(Hf) + 4 * U53 * np.abs(Hf)
        Eb = np.maximum(Eb, Eb.T) * 1.01 + 1e-300
        Hiv = [[None] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                eb = iv.mpf(float(Eb[i, j]))
                xr = iv.mpf(float(Hf[i, j].real))
                re_iv = iv.mpf([lo(xr - eb), hi(xr + eb)])
                if i == j:
                    im_iv = iv.mpf(0)
                else:
                    xi_ = iv.mpf(float(Hf[i, j].imag))
                    im_iv = iv.mpf([lo(xi_ - eb), hi(xi_ + eb)])
                Hiv[i][j] = (re_iv, im_iv)
        piv, ok = ldl_pivots(Hiv, list(range(m2)))
        Gf = FG[spec]
        dsf = np.array([fl(x) for x in dsu])
        Gfs = Gf * dsf[:, None] * dsf[None, :]
        Rn = np.array([[float(hi(Rr[i][j])) for j in range(m2)] for i in range(m2)])
        dev = np.abs(Gfs - Gm)
        tol = 1e-6 * np.maximum(1.0, np.abs(Gfs))
        res_s = {"s_over_eps2": s_, "mu_over_eps2": mu_, "N_positive_certified": True, "ub_ldl_certified_pd": ok,
                 "ub_ldl_pivot_lower_min": min(float(mpf(p_.a)) for p_ in piv), "ub_ldl_npivots": len(piv),
                 "ub_info_eig_min_midpoint": float(np.linalg.eigvalsh(Hf)[0]),
                 "gershgorin_shift_scaled_max": max(float(hi(x)) for x in rsum), "gershgorin_shift_scaled_mean": sum(float(hi(x)) for x in rsum) / m2,
                 "Gamma_scaled_radius_max": float(Rn.max()), "float_error_bound_max": float(Eb.max()),
                 "float_Gamma_inside_enclosure_fraction": float((dev <= Rn + tol).mean()),
                 "float_Gamma_max_excess_scaled": float((dev - Rn - tol).max()),
                 "float_H_eig_min_with_float_Gamma": None, "gamma_assembly_wall_s": t_g, "wall_s": time.time() - t0}
        results.append(res_s)
        print(json.dumps(res_s), flush=True)
    res = {"eps": eps, "K1": K1, "K_r": KR, "order_s": SO, "high_band": hi_row, "taus": [tA, tau, taup],
           "eta_over_eps4": {"h": fl(eta_h / e4), "W": fl(eta_W / e4), "A": fl(eta_A / e4)}, "n_coords": n,
           "ncell_quarter": NQ, "split_AB": [tsA, tsB] if SPL else None, "elimination_constants": elim, "results": results, "wall_s": time.time() - t0,
           "label": "interval-certified (augmented RI at order 3, low modes exact, upper-bound test, LDL* decision); see docstring"}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
