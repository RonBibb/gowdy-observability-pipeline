"""Route S, wave D: s_ri3.py with a row-adapted representation of Gamma (same inequality, same certificate).

Every functional is a sum over the vector functions v in {e_g, e_h, a, b, w} (a = (a_g, a_h), b = (0, b_h), w = (w_g,
w_h) the rows of the symbol) times scalar trigonometric polynomials: the low coordinates use e_g, e_h; the cross
functionals F*M~ of Rows A, B, C use a, b (after the shift by pi/2 of Row B: T(rho_S u) = sqrt(2) sgn(p1) b_h u(.+pi/2))
and w. So Gamma_ab = sum_{al, be} sum_{p,q} conj(c_a,al(p)) Phi^_{al be}(p - q) c_b,be(q), Phi_{al be} = v_al^T N^{-1} v_be.
For 2 x 2 symmetric N, v^T adj(N) v' = (J v)^T N (J v') (J the quarter rotation), so with N = sum_r w_r r^T r - D,
  Phi_{al be} = (sum_r w_r (r . J v_al)(r . J v_be) - (J v_al)^T D (J v_be)) / det N,
where r . J r = 0 exactly: a row's own functional never meets its own (large) weight, and each Phi is enclosed cell by
cell before the quadrature, so the b_h factor of the Row B functionals (and the cos factor of Row A's g-part) acts
pointwise. Parities: v(-th) = s_v D v(th), v(th + pi) = p_v v(th) with (s, p) = (+,+), (-,+), (+,-), (-,-), (+,+) for
e_g, e_h, a, b, w; Phi_{al be} is even/odd by s_al s_be (cos/sin series) and has even/odd modes by p_al p_be; the
quarter-period formulas of s_ri1.py hold for both mode parities. Everything else (far-output terms, augmentation,
upper-bound test with interval LDL*, float control) is s_ri3.py's.

usage: python -B s_ri3b.py OUT.json EPS K1 K_r s:mu [s:mu ...]     (low fields from S_RI3_LOWCACHE)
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
import s_hiband1 as H1  # noqa: E402
from s_ri import cadd, cmul, cconj, cscale, Z  # noqa: E402
from s_ri1 import R_, I_, padd, polymul, inner  # noqa: E402
from s_ri_ldl import ldl_pivots  # noqa: E402
from s_ri3 import fl, cm, load_low, hb_errors, choose_taus, gam, float_gamma, U53  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

SO = 3
A, C, E5 = HB.A, HB.C, HB.E5
lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf
NQ = int(os.environ.get("S_RI3_NCELL", "24000"))
ONE = (iv.mpf(1), iv.mpf(0))
VEC = ["g", "h", "a", "b", "w"]
PAR = {"g": (1, 1), "h": (-1, 1), "a": (1, -1), "b": (-1, -1), "w": (1, 1)}
PAIRS = [(VEC[i], VEC[j]) for i in range(5) for j in range(i, 5)]
IPOW = {0: ONE, 1: (iv.mpf(0), iv.mpf(1)), 2: (iv.mpf(-1), iv.mpf(0)), 3: (iv.mpf(0), iv.mpf(-1))}


def ptype(x, y):
    return ("cos" if PAR[x][0] * PAR[y][0] == 1 else "sin"), (0 if PAR[x][1] * PAR[y][1] == 1 else 1)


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
              "high_band_order3_floor_over_eps2": dn(s_hi / e2) if s_hi is not None else None, "wall_s": time.time() - t0}
    print(json.dumps(hi_row), flush=True)
    t1_, t2_, tA1 = 1 - iv.mpf(tau), 1 - iv.mpf(taup), 1 - iv.mpf(tA)
    wA_, wB_, wC_ = e2 * tA1, e2 * t1_, e4 * t2_
    low = load_low(os.environ["S_RI3_LOWCACHE"].split(","))
    ks = list(range(-(K1 - 2), K1 - 1, 2))
    om = lambda q: iv.sqrt(1 + iv.mpf(q) ** 2)
    sq_ac = iv.sqrt(a * C)
    raP = lambda sgn: I_(-a) if sgn == 1 else I_(a)
    raQ = R_(-a * E5)
    aG = {1: R_(-a * E5), -1: R_(-a * E5)}
    aH = {1: I_(-a), -1: I_(a)}
    wG = {0: R_(a * (rP - E5)), 2: R_(-a * (rP + E5) / 2), -2: R_(-a * (rP + E5) / 2)}
    wH = {2: I_(-a * kap / 2), -2: I_(a * kap / 2)}
    bHp = {1: R_(bB / 2), -1: R_(bB / 2)}
    sgn_p1 = 1 if fl(p1c) > 0 else -1
    assert lo(p1c) > 0 or hi(p1c) < 0
    kapB = iv.sqrt(iv.mpf(2)) * sgn_p1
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
                mo = m + sg2
                padd(Wj, mo, cscale(iv.mpf(-1), cadd(cmul(raP(sg2), vP), cmul(raQ, vQ))))
                padd(W0j, mo, cscale(iv.mpf(-1), cadd(cmul(raP(sg2), vP0), cmul(raQ, vQ0))))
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
            f_ = cadd(cadd(cscale(e2 * tA1, inner(dA[i], dA[j])), cscale(e2 * t1_ / 2, inner(dRho[i], dRho[j]))), cscale(e4 * t2_, inner(dW[i], dW[j])))
            f_ = cadd(f_, cadd(cscale(e2 * iv.mpf(tA), inner(A3f[i], A3f[j])), cadd(cscale(e2 * iv.mpf(tau) / 2, inner(B3f[i], B3f[j])),
                                                                               cscale(e4 * iv.mpf(taup), inner(W3f[i], W3f[j])))))
            FF0[i][j] = f_
    aug = [abs(k) <= KR for (k, cpt) in coords]
    # ---- functionals in the row-adapted representation ----
    fun = []
    for (k, cpt) in coords:
        fun.append({cpt: {k: ONE}})
    for j in range(n):
        cb = {m: cscale(e2 * t1_ / 2 * kapB, cmul(IPOW[m % 4], val)) for m, val in dRho[j].items()}
        fun.append({"a": {m: cscale(e2 * tA1, val) for m, val in dA[j].items()}, "b": cb,
                    "w": {m: cscale(e4 * t2_, val) for m, val in dW[j].items()}})
    m2 = 2 * n
    # (y_g, y_h) form for the float control: y = sum_al c_al v_al
    ys = []
    for f in fun:
        yg, yh = dict(f.get("g", {})), dict(f.get("h", {}))
        if "a" in f:
            for mm, val in polymul(aG, f["a"]).items():
                padd(yg, mm, val)
            for mm, val in polymul(aH, f["a"]).items():
                padd(yh, mm, val)
            for mm, val in polymul(bHp, f["b"]).items():
                padd(yh, mm, val)
            for mm, val in polymul(wG, f["w"]).items():
                padd(yg, mm, val)
            for mm, val in polymul(wH, f["w"]).items():
                padd(yh, mm, val)
        modes = set(yg) | set(yh)
        ys.append({mm: (yg.get(mm, Z), yh.get(mm, Z)) for mm in modes})
    allp = sorted(set(p for y in ys for p in y))
    allm = sorted(set(p for f in fun for c in f.values() for p in c))
    nmax = max(allm) - min(allm)
    lists = {0: list(range(0, nmax + 1, 2)), 1: list(range(1, nmax + 1, 2))}
    print(json.dumps({"n_coords": n, "Gamma_dim": m2, "max_fourier_order": nmax, "aug_coords": sum(aug), "wall_s": time.time() - t0}), flush=True)
    # ---- elimination constants (as s_ri3.py) ----
    sqv = iv.sqrt(1 + E5 ** 2)
    c1, c2 = (iv.mpf(5) / 2) ** (iv.mpf(SO) / 2), iv.mpf(5) ** (iv.mpf(SO) / 2)
    al1 = 2 * a * E5 + 2 * a * sqv * (c1 - 1)
    al2 = 2 * a * E5 * (iv.mpf(1) / 2 + c2 / 2)
    mags = {}
    for bq in ("Pg", "Ph", "Qg", "Qh"):
        lowm = max(hi(abs(low[(k, m)]["v"][bq]) * (om(m) / om(k)) ** SO) for k in ks for m in (k + 1, k - 1))
        v0b = {"Pg": c0, "Ph": C * abs(p1c) / 2, "Qg": iv.mpf(0), "Qh": E5 * iv.sqrt(a) * Ival / 2}[bq]
        highm = hi((v0b + er["entry"][bq]) * (1 + 1 / iv.mpf(K1 - 1)) ** SO)
        mags[bq] = max(lowm, highm)
    nu = iv.sqrt(sum((2 * iv.mpf(x)) ** 2 for x in mags.values()))
    elim = {"nu3_upper": upf(nu), "alpha1_upper": upf(al1), "alpha2_upper": upf(al2), "gamma_lower": HB.GAMMA,
            "nu3_mags": {bq: float(x) for bq, x in mags.items()}}
    print(json.dumps(elim), flush=True)
    # ---- float feasibility (diagnostic) ----
    FG = {}
    consts = (fl(a), fl(E5), fl(rP), fl(kap), fl(bB))
    for spec in specs:
        s_, mu_ = (float(x) for x in spec.split(":"))
        sigf = fl((iv.mpf(s_) * e2) ** 2 + eta_W + eta_A)
        Gf, nmin = float_gamma(ys, allp, m2, eps, (tA, tau, taup), consts, sigf, fl(eta_h))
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
        for dl in (0.3, 1.0, 3.0):
            Gt = Gs + dl * np.eye(m2)
            Ht = Gt + Gt @ Ls @ Gt
            scan[str(dl)] = float(np.linalg.eigvalsh((Ht + Ht.conj().T) / 2)[0])
        print(json.dumps({"spec": spec, "float_N_min_eig_over_eps4": nmin / eps ** 4, "float_shift_scan_eigmin": scan, "wall_s": time.time() - t0}), flush=True)
    # ---- cells: exact trigonometric integrals for both mode parities ----
    hq = (iv.pi / 2) / NQ
    pre = []
    for i in range(NQ):
        ta, tb = hq * i, hq * (i + 1)
        th = iv.mpf([lo(ta), hi(tb)])
        cs, sn = iv.cos(th), iv.sin(th)
        ag, ah = -2 * a * E5 * cs, 2 * a * sn
        bh = bB * cs
        wg = a * (rP - E5) - a * (rP + E5) * iv.cos(2 * th)
        wh = a * kap * iv.sin(2 * th)
        tri = {}
        for par in (0, 1):
            tri[(par, "cos")] = [(tb - ta) if nn == 0 else (iv.sin(nn * tb) - iv.sin(nn * ta)) / nn for nn in lists[par]]
            tri[(par, "sin")] = [iv.mpf(0) if nn == 0 else (iv.cos(nn * ta) - iv.cos(nn * tb)) / nn for nn in lists[par]]
        pre.append((ag, ah, bh, wg, wh, tri))
    print(json.dumps({"cells_quarter": NQ, "wall_s": time.time() - t0}), flush=True)
    w2pi = 2 / iv.pi
    results = []
    zero = iv.mpf(0)
    for spec in specs:
        s_, mu_ = (float(x) for x in spec.split(":"))
        sig = (iv.mpf(s_) * e2) ** 2 + eta_W + eta_A
        sigh = sig + eta_h
        acc = {pq: [iv.mpf(0)] * len(lists[ptype(*pq)[1]]) for pq in PAIRS}
        okN = True
        for (ag, ah, bh, wg, wh, tri) in pre:
            qgg = wA_ * ag ** 2 + wC_ * wg ** 2
            qhh = wA_ * ah ** 2 + wB_ * bh ** 2 + wC_ * wh ** 2
            detQ = wA_ * wB_ * (ag * bh) ** 2 + wA_ * wC_ * (ag * wh - ah * wg) ** 2 + wB_ * wC_ * (bh * wg) ** 2
            detN = detQ - eta_h * qgg - sig * (qgg + qhh - eta_h) + sig ** 2
            if lo(detN) <= 0 or lo(qgg - sig) <= 0:
                okN = False
                break
            # J v for v in (e_g, e_h, a, b, w) and the row dots (exact zeros where a row meets its own J)
            U = {"g": (zero, iv.mpf(1)), "h": (iv.mpf(-1), zero), "a": (-ah, ag), "b": (-bh, zero), "w": (-wh, wg)}
            rd = {"A": {"g": ah, "h": -ag, "a": None, "b": -ag * bh, "w": ah * wg - ag * wh},
                  "B": {"g": bh, "h": None, "a": bh * ag, "b": None, "w": bh * wg},
                  "C": {"g": wh, "h": -wg, "a": ag * wh - wg * ah, "b": -wg * bh, "w": None}}
            wts = {"A": wA_, "B": wB_, "C": wC_}
            for (x, y) in PAIRS:
                tot = -(sig * U[x][0] * U[y][0] + sigh * U[x][1] * U[y][1])
                for rname, dots in rd.items():
                    if dots[x] is not None and dots[y] is not None:
                        tot = tot + wts[rname] * dots[x] * dots[y]
                f = tot / detN
                fm = iv.mpf(f.mid)
                rr = hi(abs(f - fm))
                fr = iv.mpf([-rr, rr]) * hq
                kind, par = ptype(x, y)
                trig = tri[(par, kind)]
                accl = acc[(x, y)]
                for t_ in range(len(trig)):
                    accl[t_] = accl[t_] + w2pi * (fm * trig[t_] + fr)
        if not okN:
            results.append({"s_over_eps2": s_, "mu_over_eps2": mu_, "N_positive_certified": False})
            print(json.dumps(results[-1]), flush=True)
            continue
        idx = {par: {nn: t_ for t_, nn in enumerate(lists[par])} for par in (0, 1)}

        def Phat(x, y, d):
            kind, par = ptype(x, y)
            if abs(d) % 2 != par:
                return Z
            v = acc[(x, y) if (x, y) in acc else (y, x)][idx[par][abs(d)]]
            if kind == "cos":
                return R_(v)
            return I_(-(1 if d >= 0 else -1) * v)

        PH = {}
        for (x, y) in PAIRS:
            for d in range(-nmax, nmax + 1):
                val = Phat(x, y, d)
                PH[(x, y, d)] = val
                PH[(y, x, d)] = val
        PX = {x: sorted(set(p for f in fun for p in f.get(x, {}))) for x in VEC}
        Vs = []
        for fb in fun:
            Vb = {}
            for x in VEC:
                for p in PX[x]:
                    tot = Z
                    for y, cy in fb.items():
                        for q, val in cy.items():
                            ph = PH[(x, y, p - q)]
                            if ph is not Z:
                                tot = cadd(tot, cmul(ph, val))
                    Vb[(x, p)] = tot
            Vs.append(Vb)
        G = [[Z] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(i, m2):
                tot = Z
                for x, cx in fun[i].items():
                    for p, val in cx.items():
                        tot = cadd(tot, cmul(cconj(val), Vs[j][(x, p)]))
                G[i][j] = tot
        for i in range(m2):
            for j in range(i):
                G[i][j] = cconj(G[j][i])
        t_g = time.time() - t0
        if os.environ.get("S_RI3_DUMP"):
            def mr_(x):
                m_ = mpf(x.mid)
                im_ = iv.mpf(m_)
                return float(m_), float(max(hi(x - im_), hi(im_ - x)))
            Gmr = np.zeros((m2, m2)); Gmi = np.zeros((m2, m2)); Grr = np.zeros((m2, m2)); Gri = np.zeros((m2, m2))
            for i in range(m2):
                for j in range(m2):
                    Gmr[i, j], Grr[i, j] = mr_(G[i][j][0])
                    Gmi[i, j], Gri[i, j] = mr_(G[i][j][1])
            Fmr = np.zeros((n, n)); Fmi = np.zeros((n, n)); Frr = np.zeros((n, n)); Fri = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    Fmr[i, j], Frr[i, j] = mr_(FF0[i][j][0])
                    Fmi[i, j], Fri[i, j] = mr_(FF0[i][j][1])
            np.savez(os.environ["S_RI3_DUMP"] + f"_s{s_}.npz", Gmr=Gmr, Gmi=Gmi, Grr=Grr, Gri=Gri, Fmr=Fmr, Fmi=Fmi, Frr=Frr, Fri=Fri,
                     aug=np.array(aug), n=n, eps=eps, s=s_, K1=K1, KR=KR)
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
        Eb = cg * (aG_ @ aL @ aG_ + aT @ aG_) + aG_ @ Lr @ aG_ + 6 * U53 * np.abs(Hf)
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
                 "gamma_assembly_wall_s": t_g, "wall_s": time.time() - t0}
        results.append(res_s)
        print(json.dumps(res_s), flush=True)
    res = {"eps": eps, "K1": K1, "K_r": KR, "order_s": SO, "representation": "row-adapted (s_ri3b.py)", "high_band": hi_row,
           "taus": [tA, tau, taup], "eta_over_eps4": {"h": fl(eta_h / e4), "W": fl(eta_W / e4), "A": fl(eta_A / e4)}, "n_coords": n,
           "ncell_quarter": NQ, "elimination_constants": elim, "results": results, "wall_s": time.time() - t0,
           "label": "interval-certified (augmented RI at order 3, low modes exact, row-adapted Gamma, upper-bound test, LDL* decision)"}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
