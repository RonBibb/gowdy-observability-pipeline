"""Route 6A certificate for configuration D near pi/2: absorption (lever 1), free envelope (lever 2), eps_max parametrized
(lever 3). Derivation: DERIVATION_free_envelope.md. Base: route 2's homog/cert_two_ended.py (copied pieces, imports read-only).

For every eps in (0, eps_max] and every delay d in the cell [d1, d2], configuration D's kernel is excluded if
    (kappa - Delta'_rest) / (1 + zeta)  >  RHS = B (exp(B d2 (D1 + d2 D0r)) - 1),
  kappa      = max(kappa_D, kappa_fe) on every delay sub-cell (both are lower bounds for ||T_fl(gamma)|| / ||gamma||);
  kappa_D    = sqrt(inf (a_+^2 + a_-^2) / 2)                         (pointwise 2x2 form, route 2 section 3);
  kappa_fe   = (1/2) sqrt(inf_psi R(psi)), R = w - |b(psi+d)| u(psi+2d)/u(psi) - |b(psi-d)| u(psi-2d)/u(psi)
               with lower bounds on |a| (perturbation lemma) giving w from below and |b| = sqrt((1-a_+^2)(1-a_-^2)) from above;
               log u = sum_j c_j cos(2 j psi) with fixed binary64 coefficients c_j (any positive u is admissible);
  zeta       = max_{k in K_abs} sqrt(ES_k^2 + EC_k^2) / (q_k |S_1k|)_lower,
  Delta'_rest= max_{k not in K_abs} sqrt(ES_k^2 + EC_k^2)  (k > KMAX: sqrt(2) times the analytic tail),
  ES_k, EC_k = upper bounds of q_k |S_1k - S_fl,k| and |C_1k - cos(k d)| over the cell (route 2's enclosures, per k).

Usage:
  python -B cert_fe.py cells EPS NSUB d1:d2 [d1:d2 ...] [--legacy] [--no-fe] > out.json
  python -B cert_fe.py grow EPS START STOP W0 WMIN NSUB [--no-fe] > out.json
  python -B cert_fe.py growrel EPS START W0 F0 FMIN NSUB > out.json   (downward towards pi/2, width min(W0, F (d - pi/2)))
EPS, d1, d2, START, STOP, W0, WMIN are rationals (e.g. 3/10000). --legacy: route 2's section-7 inequality (K_abs = {0},
velocity error only, Delta' = sqrt(Delta_S^2 + Delta_C^{k>=1}^2)) and kappa_D only: the reproduction control.
"""
import json
import math
import os
import platform
import sys
import time
from fractions import Fraction

HOMOG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "route2_ernst_delay", "homog"))
sys.path.insert(0, HOMOG)

import mpmath  # noqa: E402
import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import scipy.optimize as so  # noqa: E402

import cert_homog as CH  # noqa: E402
import cert_homog_tight as CT  # noqa: E402
from cert_homog import Mode, iv, ivq, up  # noqa: E402
from cert_homog_angle import slab_D_exact  # noqa: E402

A = CH.A_FR
CKPT = None
JLOGU = 32
J_LADDER = (16, 32, 64, 128)
FIT_MARGIN = 2e-3
FE_MAXDEPTH = 3
FE_MAX_EVAL = 8000


# ----------------------------------------------------------------------------------------------- per-k reference errors
def per_k_errors(d1, d2, B):
    """ES_k >= q_k |S_1k - S_fl,k|, EC_k >= |C_1k - cos(k d)|, QS_k <= q_k |S_1k| over [d1, d2] (k = 0..KMAX), and the
    analytic tail bound for k > KMAX (same for both). Enclosures as in route 2's delta_bound / delta_C_bound."""
    assert d1 >= 1, "q_k = k for k >= 1 needs d >= 1"
    dm = (d1 + d2) / 2
    hcell = d2 - d1
    c1, cm = A + d1, A + dm
    jmax = int((d2 + 2 * CH.H) // CH.H) + 1
    mu = ivq(CH.MU)
    a_iv = ivq(A)
    D1i, D2i = ivq(d1), ivq(d2)
    Dc = iv.mpf([D1i.a, D2i.b])
    Cc = a_iv + Dc
    mv = ivq(hcell) / 2 * mu * D2i * B / (a_iv * ivq(c1))
    ES, EC, QS = {}, {}, {}
    eS0 = Dc - iv.sqrt(a_iv * Cc) * iv.log(Cc / a_iv)
    ES[0] = (abs(eS0) / Dc).b
    eC0 = iv.sqrt(Cc / a_iv) * (1 - iv.log(Cc / a_iv) / 2) - 1
    EC[0] = abs(eC0).b
    QS[0] = (iv.sqrt(a_iv * Cc) * iv.log(Cc / a_iv) / Dc).a
    y_a = 1 / iv.sqrt(a_iv)
    yp_a = -1 / (2 * a_iv * iv.sqrt(a_iv))
    for k in range(1, CH.KMAX + 1):
        m1 = Mode(k, 0, 1, jmax)
        y1c, _ = m1.at(dm)
        w1 = iv.sqrt(ivq(cm) / a_iv) * y1c
        wfl = iv.sin(k * ivq(dm)) / k
        ES[k] = (k * abs(w1 - wfl) + mv).b
        m0 = Mode(k, 1, 0, jmax)
        y0c, _ = m0.at(dm)
        z1 = iv.sqrt(ivq(cm)) * (y_a * y0c + yp_a * y1c)
        EC[k] = (abs(z1 - iv.cos(k * ivq(dm))) + mv).b
        QS[k] = (abs(iv.sin(k * Dc)) - iv.mpf(ES[k])).a
    tail = (B * mu * D2i / (a_iv * ivq(c1) * (CH.KMAX + 1))).b
    return ES, EC, QS, tail


def absorption(ES, EC, QS, tail, Kabs):
    zeta = mpmath.mpf(0)
    for k in Kabs:
        if QS[k] <= 0:
            return None
        zeta = max(zeta, (iv.sqrt(iv.mpf(ES[k]) ** 2 + iv.mpf(EC[k]) ** 2) / iv.mpf(QS[k])).b)
    rest = [iv.sqrt(iv.mpf(ES[k]) ** 2 + iv.mpf(EC[k]) ** 2).b for k in ES if k not in Kabs]
    rest.append((iv.sqrt(2 * iv.mpf(tail) ** 2)).b)
    return zeta, max(rest)


KABS_CANDIDATES = [(), (0,), (0, 1), (0, 1, 3), (0, 1, 3, 5), (0, 1, 3, 5, 7, 9, 11, 13, 15), (0, 1, 2), (0, 1, 2, 3)]


# ----------------------------------------------------------------------------------------------- background per sub-cell
def subcell_background(D, m, bs, em):
    Mu_c, Mw_c = bs["Mu"][-1], bs["Mw"][-1]
    Ac, _ = m.at(D)
    C = ivq(A) + D
    PHc = ivq(Fraction(1, 5)) - iv.log(C / 2) / 2
    Bc = iv.exp(PHc) * iv.cos(D)
    U = em ** 2 * Mu_c * D
    x = em * abs(Ac) + U
    al = em * Mu_c
    be = iv.exp(PHc) * ((iv.exp(x) - 1) * abs(iv.cos(D)) + iv.exp(x) * em * Mw_c)
    rho = iv.mpf(iv.sqrt(al ** 2 + be ** 2).b)
    Ea = iv.exp(ivq(Fraction(1, 5)))
    rho_a = iv.mpf((Ea * (iv.exp(em) - 1)).b)
    return dict(Ac=Ac, Bc=Bc, rho=rho, rho_a=rho_a, Ea=Ea, Pm=(Bc - Ac * Ea) / 2, Pp=(Bc + Ac * Ea) / 2)


def alpha_lower(cross, V2, nu2, rho, rho_a):
    """Lower bound of |<n, nu>| from the leading cross product (perturbation lemma, route 2 section 6a). None: the terminal
    tangent enclosure is not bounded away from zero on this box."""
    if V2.a <= 0:
        return None
    Vn = iv.sqrt(V2)
    nun = iv.sqrt(nu2)
    s_eta = (rho / Vn.a + rho_a / nun.a).b
    if (rho / Vn.a).b >= 1:
        return None
    if s_eta >= 1:
        return mpmath.mpf(0)
    a0 = min((abs(cross) / (Vn * nun)).a, mpmath.mpf(1))
    c_eta = iv.sqrt(1 - iv.mpf(s_eta) ** 2).a
    a0i = iv.mpf(a0)
    al = (a0i * c_eta - iv.sqrt(1 - a0i ** 2) * s_eta).a
    return max(al, mpmath.mpf(0))


# ----------------------------------------------------------------------------------------------- kappa_D (route 2's form)
def kappa_D_sub(D, g, target, n0=256, min_w=2.0 ** -18, max_eval=400000):
    TWO_PI = 2 * iv.pi
    sD = iv.sin(D)
    worst, evals = mpmath.inf, 0
    boxes = [iv.mpf([(TWO_PI * k / n0).a, (TWO_PI * (k + 1) / n0).b]) for k in range(n0)]
    while boxes:
        new = []
        for X in boxes:
            evals += 1
            nu2 = iv.sin(X) ** 2 + (g["Ea"] * iv.cos(X)) ** 2
            lo2, ok = mpmath.mpf(0), True
            for sign in (1, -1):
                Xs = X + sign * D
                V2 = (g["Ac"] * iv.sin(Xs)) ** 2 + (g["Bc"] * iv.cos(Xs)) ** 2
                cross = g["Pm"] * iv.sin(2 * X + sign * D) - sign * g["Pp"] * sD
                al = alpha_lower(cross, V2, nu2, g["rho"], g["rho_a"])
                if al is None:
                    ok = False
                    break
                lo2 += (iv.mpf(al) ** 2).a
            kap = mpmath.sqrt(lo2 / 2) if ok else mpmath.mpf(0)
            if ok and kap > target:
                worst = min(worst, kap)
            elif (X.b - X.a) < min_w or evals > max_eval:
                return None, dict(evaluations=evals, fail_box=[float(X.a), float(X.b)], kappa_lower=float(kap),
                                  tangent_enclosed=ok)
            else:
                mid = X.mid
                new += [iv.mpf([X.a, mid]), iv.mpf([mid, X.b])]
        boxes = new
    return worst, dict(evaluations=evals)


# ----------------------------------------------------------------------------------------------- free envelope
def R_float(psi, d, A_, B_, E_, rho, rho_a, c, margin=0.0):
    """Float version of the interval bound R_lower (used only to choose u; the certificate re-evaluates in intervals)."""
    Pm, Pp = (B_ - A_ * E_) / 2, (B_ + A_ * E_) / 2

    def al(cross, V2, nu2):
        Vn, nun = np.sqrt(V2), np.sqrt(nu2)
        s = rho / Vn + rho_a / nun
        a0 = np.minimum(np.abs(cross) / (Vn * nun), 1.0)
        v = a0 * np.sqrt(np.maximum(1 - s ** 2, 0)) - np.sqrt(1 - a0 ** 2) * s
        return np.where(s < 1, np.maximum(v - margin, 0), 0.0)

    V2 = lambda x: (A_ * np.sin(x)) ** 2 + (B_ * np.cos(x)) ** 2  # noqa: E731
    nu2 = lambda x: np.sin(x) ** 2 + (E_ * np.cos(x)) ** 2  # noqa: E731
    a1 = al(Pm * np.sin(2 * psi - d) - Pp * np.sin(d), V2(psi), nu2(psi - d))
    a2 = al(Pm * np.sin(2 * psi + d) + Pp * np.sin(d), V2(psi), nu2(psi + d))
    a3 = al(Pm * np.sin(2 * psi + 3 * d) - Pp * np.sin(d), V2(psi + 2 * d), nu2(psi + d))
    a4 = al(Pm * np.sin(2 * psi - 3 * d) + Pp * np.sin(d), V2(psi - 2 * d), nu2(psi - d))
    w = 2 + a1 ** 2 + a2 ** 2
    bp = np.sqrt((1 - a3 ** 2) * (1 - a2 ** 2))
    bm = np.sqrt((1 - a1 ** 2) * (1 - a4 ** 2))
    return w, bp, bm


def fit_logu(d, A_, B_, E_, rho, rho_a, J=JLOGU, N=192, adaptJ=True, rD=0.0):
    dl = abs(d - np.pi / 2)
    if adaptJ and dl < 0.005:
        J = int(min(128, round(JLOGU * np.sqrt(0.005 / dl))))
    N = int(min(1024, max(N, 4 * J, 6 / np.sqrt(max(dl, 1e-12)))))
    """Ground state of the worst-case operator w - b S - S* b (Fourier truncation), log fitted by cos(2 j psi), refined by
    maximizing the soft-min of R over the coefficients."""
    M = 8192
    psi = 2 * np.pi * np.arange(M) / M
    w, bp, _ = R_float(psi, d, A_, B_, E_, rho, rho_a, None)
    fh_w = np.fft.fft(w) / M
    fh_b = np.fft.fft(bp) / M
    idx = np.arange(0, 2 * N + 1)
    Tw = sla.toeplitz(fh_w[idx % M], fh_w[(-idx) % M])
    Tb = sla.toeplitz(fh_b[idx % M], fh_b[(-idx) % M])
    ks = np.arange(-N, N + 1)
    ph = np.exp(2j * ks * d)
    Hm = Tw - Tb * ph[None, :] - np.conj(ph)[:, None] * Tb
    Hm = (Hm + Hm.conj().T) / 2
    lam, vec = sla.eigh(Hm, subset_by_index=[0, 0])
    phi = np.exp(1j * np.outer(psi, ks)) @ vec[:, 0]
    j0 = int(np.argmax(np.abs(phi)))
    phi = np.real(phi * np.conj(phi[j0]) / abs(phi[j0]))
    amp = np.abs(phi)
    lg = np.log(np.maximum(amp, amp.max() * 1e-14))
    jj = np.arange(1, J + 1)
    Cm = np.cos(2 * np.outer(psi, jj))
    c0, *_ = np.linalg.lstsq(Cm, lg - lg.mean(), rcond=None)
    Mf = 2 ** 14
    pf = 2 * np.pi * np.arange(Mf) / Mf
    wv, bpv, bmv = R_float(pf, d, A_, B_, E_, rho, rho_a, None, margin=FIT_MARGIN)
    C0 = np.cos(2 * np.outer(pf, jj))
    Dp = np.cos(2 * np.outer(pf + 2 * d, jj)) - C0
    Dm = np.cos(2 * np.outer(pf - 2 * d, jj)) - C0
    # robustness against the delay sub-cell: the interval exponent carries +-2 rD |(log u)'(psi +- 2d)|; the fit charges 3 rD |.|
    Lp = -(2 * jj)[None, :] * np.sin(2 * np.outer(pf + 2 * d, jj))
    Lm = -(2 * jj)[None, :] * np.sin(2 * np.outer(pf - 2 * d, jj))
    kr = 3.0 * rD

    def score(c, beta):
        lp, lm = Lp @ c, Lm @ c
        ep, em_ = np.exp(Dp @ c + kr * np.abs(lp)), np.exp(Dm @ c + kr * np.abs(lm))
        R = wv - bpv * ep - bmv * em_
        m = R.min()
        wts = np.exp(-beta * (R - m))
        val = m - np.log(wts.mean()) / beta
        p = wts / wts.sum()
        grad = p @ (-(bpv * ep)[:, None] * (Dp + kr * np.sign(lp)[:, None] * Lp)
                    - (bmv * em_)[:, None] * (Dm + kr * np.sign(lm)[:, None] * Lm))
        return -val, -grad

    best = c0
    for beta in (30.0, 100.0, 300.0, 1000.0, 3000.0, 1e4, 3e4, 1e5):
        r = so.minimize(score, best, args=(beta,), jac=True, method="L-BFGS-B", options=dict(maxiter=400))
        best = r.x
    ep, em_ = np.exp(Dp @ best + kr * np.abs(Lp @ best)), np.exp(Dm @ best + kr * np.abs(Lm @ best))
    Rmin = float((wv - bpv * ep - bmv * em_).min())
    return best, Rmin, float(lam[0])


def kappa_fe_sub(D, g, c, lam_target, dc, n0=256, min_w=2.0 ** -24, max_eval=25000):
    """Interval lower bound of inf_psi R(psi) over psi in [0, pi] (the bound is pi-periodic in psi) and d in D.
    The u-ratio exponents use a centred form in d about the exact rational point dc in D:
      E+(psi, d) = log u(psi+2d) - log u(psi) in E+(psi, dc) + (D - dc) 2 (log u)'(psi + 2D),
      E-(psi, d) = log u(psi-2d) - log u(psi) in E-(psi, dc) - (D - dc) 2 (log u)'(psi - 2D),
    with E+(psi, dc) = -2 sum c_j sin(2j psi + 2j dc) sin(2j dc), E-(psi, dc) = 2 sum c_j sin(2j psi - 2j dc) sin(2j dc)."""
    PI = iv.pi
    sD = iv.sin(D)
    J = len(c)
    cj = [iv.mpf(mpmath.mpf(float(x))) for x in c]
    dci = ivq(dc)
    Dm = D - dci
    s2jc = [iv.sin(2 * (j + 1) * dci) for j in range(J)]
    Pm, Pp, Ac, Bc, Ea, rho, rho_a = g["Pm"], g["Pp"], g["Ac"], g["Bc"], g["Ea"], g["rho"], g["rho_a"]

    def V2(x):
        return (Ac * iv.sin(x)) ** 2 + (Bc * iv.cos(x)) ** 2

    def nu2(x):
        return iv.sin(x) ** 2 + (Ea * iv.cos(x)) ** 2

    def dlogu(Y):
        s_ = iv.mpf(0)
        for j in range(J):
            s_ += cj[j] * (2 * (j + 1)) * iv.sin(2 * (j + 1) * Y)
        return -s_

    worst, evals = mpmath.inf, 0
    boxes = [iv.mpf([(PI * k / n0).a, (PI * (k + 1) / n0).b]) for k in range(n0)]
    while boxes:
        new = []
        for X in boxes:
            evals += 1
            Vpsi = V2(X)
            a1 = alpha_lower(Pm * iv.sin(2 * X - D) - Pp * sD, Vpsi, nu2(X - D), rho, rho_a)
            a2 = alpha_lower(Pm * iv.sin(2 * X + D) + Pp * sD, Vpsi, nu2(X + D), rho, rho_a)
            a3 = alpha_lower(Pm * iv.sin(2 * X + 3 * D) - Pp * sD, V2(X + 2 * D), nu2(X + D), rho, rho_a)
            a4 = alpha_lower(Pm * iv.sin(2 * X - 3 * D) + Pp * sD, V2(X - 2 * D), nu2(X - D), rho, rho_a)
            if a1 is None or a2 is None or a3 is None or a4 is None:
                val, ok = mpmath.mpf(-1), False
            else:
                A1, A2, A3, A4 = (iv.mpf(x) for x in (a1, a2, a3, a4))
                w = 2 + A1 ** 2 + A2 ** 2
                bp = iv.sqrt(1 - A3 ** 2) * iv.sqrt(1 - A2 ** 2)
                bm = iv.sqrt(1 - A1 ** 2) * iv.sqrt(1 - A4 ** 2)
                # centred form in psi about the exact point xc, then in d about dc:
                #   E+(X, dc) in E+(xc, dc) + (X - xc) dE+/dpsi(X, dc),  dE+/dpsi = -2 sum c_j 2j cos(2j psi + 2j dc) sin(2j dc)
                xc = iv.mpf(X.mid)
                Xm = X - xc
                Ep0, Em0, dEp, dEm = iv.mpf(0), iv.mpf(0), iv.mpf(0), iv.mpf(0)
                for j in range(J):
                    jj = 2 * (j + 1)
                    Ep0 += cj[j] * iv.sin(jj * xc + jj * dci) * s2jc[j]
                    Em0 += cj[j] * iv.sin(jj * xc - jj * dci) * s2jc[j]
                    dEp += cj[j] * jj * iv.cos(jj * X + jj * dci) * s2jc[j]
                    dEm += cj[j] * jj * iv.cos(jj * X - jj * dci) * s2jc[j]
                Eplus = -2 * Ep0 - 2 * Xm * dEp + Dm * 2 * dlogu(X + 2 * D)
                Eminus = 2 * Em0 + 2 * Xm * dEm - Dm * 2 * dlogu(X - 2 * D)
                R = w - bp * iv.exp(Eplus) - bm * iv.exp(Eminus)
                val, ok = R.a, True
            if ok and val > lam_target:
                worst = min(worst, val)
            elif (X.b - X.a) < min_w or evals > max_eval:
                return None, dict(evaluations=evals, fail_box=[float(X.a), float(X.b)], R_lower=float(val),
                                  tangent_enclosed=ok, lam_target=float(lam_target))
            else:
                mid = X.mid
                new += [iv.mpf([X.a, mid]), iv.mpf([mid, X.b])]
        boxes = new
    return worst, dict(evaluations=evals)


# ----------------------------------------------------------------------------------------------- one cell
def cell(d1, d2, eps_max, nsub, legacy=False, use_fe=True, fe_n0=256):
    t0 = time.time()
    em = ivq(eps_max)
    tiles = CT.tiles_on(A + d2)
    bs = CT.bootstrap(tiles, em)
    D1, D0r = slab_D_exact(tiles, bs, em)
    B = iv.exp(iv.mpf(max(1.0, float(up(ivq(CH.MU) * (ivq(d2) / ivq(A)) ** 2)))) / 2)
    D2i = ivq(d2)
    rhs = B * (iv.exp(B * D2i * (D1 + D2i * D0r)) - 1)
    ES, EC, QS, tail = per_k_errors(d1, d2, B)
    if legacy:
        dS = max(max(ES.values()), tail)
        dC1 = max(max(v for k, v in EC.items() if k >= 1), tail)
        Dp = iv.sqrt(iv.mpf(dS) ** 2 + iv.mpf(dC1) ** 2).b
        a_iv = ivq(A)
        Dc = iv.mpf([ivq(d1).a, ivq(d2).b])
        Cc = a_iv + Dc
        zeta = (iv.mpf(EC[0]) * Dc / (iv.sqrt(a_iv * Cc) * iv.log(Cc / a_iv))).b
        Kabs = "legacy section 7"
    else:
        best = None
        for K in KABS_CANDIDATES:
            r = absorption(ES, EC, QS, tail, K)
            if r is None:
                continue
            tgt = (iv.mpf(r[1]) + (1 + iv.mpf(r[0])) * rhs).b
            if best is None or tgt < best[0]:
                best = (tgt, K, r[0], r[1])
        _, Kabs, zeta, Dp = best
    zeta_iv, Dp_iv = iv.mpf(zeta), iv.mpf(Dp)
    target = (Dp_iv + (1 + zeta_iv) * rhs).b
    lam_target = (4 * iv.mpf(target) ** 2).b
    jmax = int((d2 + 2 * CH.H) // CH.H) + 1
    m = Mode(1, 1, 0, jmax)
    subs, kap_min, ok = [], mpmath.inf, True
    def fe_piece(a1, a2, depth):
        """kappa lower bound on the delay sub-cell [a1, a2]: free envelope, split in d (up to FE_MAXDEPTH) when the
        psi-refinement stalls, then route 2's kappa_D as a fallback. Returns (kappa or None, list of records)."""
        D = iv.mpf([ivq(a1).a, ivq(a2).b])
        g = subcell_background(D, m, bs, em)
        rec = dict(sub=[str(a1), str(a2)], depth=depth, rho=float(g["rho"].b), A=float(g["Ac"].mid), B=float(g["Bc"].mid))
        if use_fe and not legacy:
            dmid = float((a1 + a2) / 2)
            fargs = (dmid, float(g["Ac"].mid), float(g["Bc"].mid), float(g["Ea"].mid), float(g["rho"].b), float(g["rho_a"].b))
            for J in J_LADDER:
                c, Rf, lamf = fit_logu(*fargs, J=J, adaptJ=False, rD=float(a2 - a1) / 2)
                if Rf > 4 * float(lam_target):
                    break
            rec.update(J=len(c), fe_float_Rmin=Rf, fe_float_worstcase_bottom=lamf, logu_coef=[float(x) for x in c])
            if Rf > float(lam_target):
                lam, info = kappa_fe_sub(D, g, c, lam_target, (a1 + a2) / 2, n0=fe_n0,
                                         min_w=max(2.0 ** -24, float(a2 - a1) / 20), max_eval=FE_MAX_EVAL)
                rec["fe_info"] = info
                if lam is not None:
                    kap = mpmath.sqrt(lam) / 2
                    rec.update(R_inf_lower=float(lam), kappa_fe_lower=float(kap))
                    return kap, [rec]
                if depth < FE_MAXDEPTH:
                    mid = (a1 + a2) / 2
                    k1, r1 = fe_piece(a1, mid, depth + 1)
                    if k1 is not None:
                        k2, r2 = fe_piece(mid, a2, depth + 1)
                        if k2 is not None:
                            return min(k1, k2), r1 + r2
                    return None, [rec]
        kD, info = kappa_D_sub(D, g, target, max_eval=(400000 if (legacy or not use_fe) else 4000))
        rec["kD_info"] = info
        if kD is not None:
            rec["kappa_D_lower"] = float(kD)
        return kD, [rec]

    for s in range(nsub):
        a1 = d1 + (d2 - d1) * Fraction(s, nsub)
        a2 = d1 + (d2 - d1) * Fraction(s + 1, nsub)
        kap, recs = fe_piece(a1, a2, 0)
        subs += recs
        if kap is None:
            ok = False
            break
        kap_min = min(kap_min, kap)
    out = dict(cell=[str(d1), str(d2)], d=[float(d1), float(d2)], eps_max=str(eps_max), legacy=legacy, use_fe=use_fe,
               D1_upper=float(D1.b), D0r_upper=float(D0r.b), B=float(B.b), rhs_upper=float(rhs.b),
               K_abs=list(Kabs) if not isinstance(Kabs, str) else Kabs, zeta_upper=float(zeta), Delta_rest_upper=float(Dp),
               target=float(target), ES_upper={str(k): float(v) for k, v in list(ES.items())[:8]},
               EC_upper={str(k): float(v) for k, v in list(EC.items())[:8]}, QS_lower={str(k): float(v) for k, v in list(QS.items())[:8]},
               tail_upper=float(tail), bootstrap=dict(B_u=float(bs["B_u"].b), B_w=float(bs["B_w"].b)), subcells=subs)
    if ok:
        lhs = (iv.mpf(kap_min) - Dp_iv) / (1 + zeta_iv)
        out.update(kappa_lower=float(kap_min), lhs_lower=float(lhs.a), ratio_lower=float((lhs / rhs).a), holds=bool(lhs.a > rhs.b))
        if not legacy:
            # every K_abs gives a valid inequality; with kappa known, report the K_abs with the largest ratio
            bestK = None
            for K in KABS_CANDIDATES:
                r_ = absorption(ES, EC, QS, tail, K)
                if r_ is None:
                    continue
                lhsK = (iv.mpf(kap_min) - iv.mpf(r_[1])) / (1 + iv.mpf(r_[0]))
                if bestK is None or (lhsK / rhs).a > bestK[0]:
                    bestK = ((lhsK / rhs).a, K, r_[0], r_[1], lhsK.a)
            if bestK[0] > out["ratio_lower"]:
                out.update(ratio_lower=float(bestK[0]), K_abs_final=list(bestK[1]), zeta_final=float(bestK[2]),
                           Delta_rest_final=float(bestK[3]), lhs_lower=float(bestK[4]), holds=bool(bestK[4] > rhs.b))
    else:
        out.update(holds=False)
    out["wall_seconds"] = time.time() - t0
    return out


def grow(start, stop, w0, wmin, nsub, eps_max, use_fe):
    up_dir = stop > start
    d, w, cells, t0, last_fail = start, w0, [], time.time(), None
    while True:
        l, h = (d, min(d + w, stop)) if up_dir else (max(d - w, stop), d)
        try:
            r = cell(l, h, eps_max, nsub, use_fe=use_fe)
            ok = r["holds"]
        except AssertionError as exc:
            r, ok = {"cell": [str(l), str(h)], "error": str(exc)}, False
        print(json.dumps(dict(cell=[str(l), str(h)], d=[float(l), float(h)], holds=ok, ratio=r.get("ratio_lower"),
                              kappa=r.get("kappa_lower"), target=r.get("target"), sec=round(r.get("wall_seconds", 0), 1))),
              file=sys.stderr, flush=True)
        if ok:
            cells.append(r)
            d = h if up_dir else l
            if d == stop:
                break
            w = min(2 * w, w0)
        else:
            last_fail = r
            w = w / 2
            if w < wmin:
                break
    span = [min(Fraction(c["cell"][0]) for c in cells), max(Fraction(c["cell"][1]) for c in cells)] if cells else None
    return dict(grow=dict(start=str(start), stop=str(stop), w0=str(w0), wmin=str(wmin), nsub=nsub, eps_max=str(eps_max)),
                certified_interval=[str(span[0]), str(span[1]), float(span[0]), float(span[1])] if span else None,
                reached_stop=(d == stop), last_failure=last_fail, cells=cells, wall_seconds=time.time() - t0)


def growrel(start, w0, f0, fmin, nsub, eps_max, use_fe, center=Fraction(15707963267948966, 10 ** 16)):
    """Grow downward from start towards pi/2 with cell width min(w0, f (d - center)); on failure f halves, down to fmin.
    center is a rational just below pi/2 (pi/2 - 1.6e-17 < center < pi/2), used only to size cells."""
    d, f, cells, t0, last_fail = start, f0, [], time.time(), None
    while True:
        w = min(w0, f * (d - center))
        l = Fraction(math.floor((d - w) * 2 ** 36), 2 ** 36)      # dyadic endpoints (exact, short)
        h = d
        try:
            r = cell(l, h, eps_max, nsub, use_fe=use_fe)
            ok = r["holds"]
        except AssertionError as exc:
            r, ok = {"cell": [str(l), str(h)], "error": str(exc)}, False
        print(json.dumps(dict(cell=[str(l), str(h)], d=[float(l), float(h)], holds=ok, ratio=r.get("ratio_lower"),
                              kappa=r.get("kappa_lower"), target=r.get("target"), sec=round(r.get("wall_seconds", 0), 1))),
              file=sys.stderr, flush=True)
        if ok:
            cells.append(r)
            d = l
            f = min(2 * f, f0)
            if CKPT:
                with open(CKPT, "w") as fh:
                    json.dump(dict(partial=True, eps_set=f"(0, {eps_max}]", cells=cells), fh)
        else:
            last_fail = r
            f = f / 2
            if f < fmin:
                break
    span = [min(Fraction(c["cell"][0]) for c in cells), max(Fraction(c["cell"][1]) for c in cells)] if cells else None
    return dict(growrel=dict(start=str(start), w0=str(w0), f0=str(f0), fmin=str(fmin), nsub=nsub, eps_max=str(eps_max)),
                certified_interval=[str(span[0]), str(span[1]), float(span[0]), float(span[1])] if span else None,
                last_failure=last_fail, cells=cells, wall_seconds=time.time() - t0)


def meta():
    return dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, numpy=np.__version__,
                method="configuration D, homogeneous reference, sup-norm bootstrap; lever 1 absorption over K_abs; lever 2 "
                       "free envelope with a fixed positive test function u (DERIVATION_free_envelope.md)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    legacy, use_fe = "--legacy" in flags, "--no-fe" not in flags
    for fl in flags:
        if fl.startswith("--ckpt="):
            CKPT = fl.split("=", 1)[1]
    if args[0] == "cells":
        eps_max, nsub = Fraction(args[1]), int(args[2])
        cells = []
        for spec in args[3:]:
            lo, hi = (Fraction(x) for x in spec.split(":"))
            r = cell(lo, hi, eps_max, nsub, legacy=legacy, use_fe=use_fe)
            print(json.dumps(dict(cell=r["cell"], holds=r["holds"], ratio=r.get("ratio_lower"), kappa=r.get("kappa_lower"),
                                  target=r["target"], K_abs=r["K_abs"], zeta=r["zeta_upper"], Drest=r["Delta_rest_upper"],
                                  sec=round(r["wall_seconds"], 1))), file=sys.stderr, flush=True)
            cells.append(r)
        print(json.dumps(dict(meta=meta(), eps_set=f"(0, {eps_max}]", legacy=legacy, use_fe=use_fe, cells=cells), indent=1))
    elif args[0] == "grow":
        eps_max = Fraction(args[1])
        start, stop, w0, wmin = (Fraction(x) for x in args[2:6])
        nsub = int(args[6])
        print(json.dumps(dict(meta=meta(), eps_set=f"(0, {eps_max}]", **grow(start, stop, w0, wmin, nsub, eps_max, use_fe)),
                         indent=1))
    elif args[0] == "growrel":
        eps_max = Fraction(args[1])
        start, w0, f0, fmin = (Fraction(x) for x in args[2:6])
        nsub = int(args[6])
        print(json.dumps(dict(meta=meta(), eps_set=f"(0, {eps_max}]", **growrel(start, w0, f0, fmin, nsub, eps_max, use_fe)),
                         indent=1))
    else:
        raise SystemExit(__doc__)
