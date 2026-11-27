"""Route S, wave C (SA): S-a with sharp multiplier weights. Identical to s_bound.py except the coefficient algebra:
the Peetre factor (1 + |l|)^s per Fourier mode l is replaced by the exact norm of multiplication by e^{il th} on H^s,
c_l^(s) = max_k (<k + l>/<k>)^s (exact rational maximum over the integers, then the s/2 power in intervals). c is
submultiplicative, so the algebra ||g h|| <= ||g|| ||h|| and the multiplier bound ||g u||_{H^s} <= ||g|| ||u||_{H^s}
hold with these weights, and every energy step of s_bound.py carries over. The H^{s+1} norm of the background remainder
keeps the factor 2 of s_bound.py (||p~||_{s+1} <= ||p~||_s + ||p~_th||_s, valid since c_l^(s+1) <= (1 + |l|) c_l^(s)).

usage: python -B s_bound_tele.py OUT.json [N] [s] [eps0 ...]

Wave C, telescoped hierarchy (this file, s_bound_tele.py): the first- and second-order fields Z1, Z2 are split into
their Fourier-shift components (Z1: shifts +-1; Z2: 0, +-2). Each component is T_L f with T_L = shift(L) o diagonal,
so its order-s energy is at most c_|L| times its order-zero energy, and the order-zero energies are propagated with
the per-mode amplitudes of the coefficients (no weights). The order-s energies of Z1, Z2 are then
sum_L c_|L| E0(component), instead of products of c_l over the coupling steps (c_0 = 1 for the shift-0 part of Z2).
"""
import json
import os
import sys
import time

from mpmath import iv, mpf

iv.dps = 30
PI1_VALID = os.environ.get("S_PI1", "1") == "1"
LC0 = os.environ.get("S_LC0", "1") == "1"
BG_TELE = os.environ.get("S_BG_TELE", "1") == "1"   # telescoped background sources (wave C)   # Lc from the order-zero run (wave C)
_LC0 = {}   # validated pi_1 bounds (wave C); 0 reproduces the first sharp run
A = iv.mpf(2)
PI = iv.pi
T = PI / 2
C = A + T
E04 = iv.exp(iv.mpf("0.4"))
E02 = iv.exp(iv.mpf("0.2"))
EM02 = iv.exp(iv.mpf("-0.2"))


def up(x):
    return iv.mpf(x.b) if isinstance(x, type(iv.mpf(1))) else iv.mpf(x)


def hull(a, b):
    return iv.mpf([min(a.a, b.a), max(a.b, b.b)])


def nn(x):
    """Upper bound as a nonnegative interval [0, sup]."""
    return iv.mpf([0, x.b])


class Lin:
    """c_P ||f_P|| + c_Q ||f_Q|| with nonnegative coefficients (upper bounds)."""

    def __init__(self, cP=0, cQ=0):
        self.cP = nn(iv.mpf(cP))
        self.cQ = nn(iv.mpf(cQ))

    def __add__(self, o):
        return Lin(self.cP + o.cP, self.cQ + o.cQ)

    def __mul__(self, s):
        s = nn(iv.mpf(s))
        return Lin(self.cP * s, self.cQ * s)

    __rmul__ = __mul__

    def norm(self):
        return iv.sqrt(self.cP ** 2 + self.cQ ** 2)

    def js(self):
        return {"cP": float(self.cP.b), "cQ": float(self.cQ.b)}


def sigma_max(forms):
    g11 = sum((f.cP ** 2 for f in forms), iv.mpf(0))
    g22 = sum((f.cQ ** 2 for f in forms), iv.mpf(0))
    g12 = sum((f.cP * f.cQ for f in forms), iv.mpf(0))
    lam = (g11 + g22) / 2 + iv.sqrt(((g11 - g22) / 2) ** 2 + g12 ** 2)
    return iv.sqrt(lam)


def rt(x, y):
    return iv.sqrt(x ** 2 + y ** 2)


def cl(l, s):
    """max over integers k of (<k + l>/<k>)^s, <k> = (1 + k^2)^(1/2): exact rational maximum, then the power."""
    from fractions import Fraction as Fr
    best = max(Fr(1 + (k + l) ** 2, 1 + k * k) for k in range(-4 * l - 8, 4 * l + 9))
    return iv.sqrt(iv.mpf(best.numerator) / iv.mpf(best.denominator)) ** s


_P1 = None


def _p1():
    global _P1
    if _P1 is None:
        sys.path.insert(0, "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/referee_route1/two_ended")
        import ref_homog_cell as RC
        from fractions import Fraction as Fr
        _P1 = (RC, RC.P1(Fr(357079632680, 10 ** 11)))
    return _P1


def pi1_sup(t0, t1):
    """Validated sup of |pi_1| and |pi_1'| over [t0, t1] (referee's Taylor steps), as upper-bound intervals."""
    from fractions import Fraction as Fr
    import math as _m
    RC, P = _p1()
    tlo = Fr(_m.floor(float(t0.a) * 10 ** 12) - 1, 10 ** 12)
    thi = Fr(_m.ceil(float(t1.b) * 10 ** 12) + 1, 10 ** 12)
    tlo = max(tlo, Fr(2))
    thi = min(thi, Fr(357079632680, 10 ** 11))
    sv, sd = mpf(0), mpf(0)
    for b, h, *_ in P.steps:
        lo_, hi_ = max(tlo, b), min(thi, b + h)
        if lo_ < hi_:
            v, dv = P.on(lo_, hi_)
            sv = max(sv, abs(v).b)
            sd = max(sd, abs(dv).b)
    return iv.mpf(sv), iv.mpf(sd)


def run(s, eps0, N, K1=None):
    """Returns the bound and every intermediate constant for order s and amplitude range (0, eps0].

    K1 given (high-band version, s = 3): the weight <k>^3 is replaced by omega(k) = max(<k>, K1/2)^3, for which
    omega(k) <= (1 + 2|l|/K1)^3 omega(k - l); coefficients are then measured with weights (1 + 2|l|/K1)^3. For inputs
    supported in |k| >= K1, ||Omega f|| = ||f||_{H^3}, and every order-three reading norm is <= its Omega norm, so the
    result bounds the order-three remainder on the high band |k| >= K1."""
    eps = iv.mpf(eps0)
    if K1 is None:
        w1, w2, w3 = cl(1, s), cl(2, s), cl(3, s)                       # sharp multiplier norms of e^{+-il th} on H^s
        w1n, w2n = cl(1, s + 1), cl(2, s + 1)                           # on H^{s+1} (OQ readout)
    else:
        wl = lambda l: (1 + iv.mpf(2 * l) / K1) ** 3
        w1, w2, w3 = wl(1), wl(2), wl(3)
        w1n, w2n = 2 * wl(1), 3 * wl(2)
    cos2 = (1 + w2) / 2                                                 # ||cos^2 th||_{A_s}
    cos2n = (1 + w2n) / 2
    cos3 = (3 * w1 + w3) / 4                                            # ||cos^3 th||_{A_s}
    h = T / N
    # background-remainder bootstrap bound (checked below): N_P, N_Q <= Bboot on [a, c]
    Bboot = iv.mpf(40) * w3
    # --- state of the integration (all nondecreasing upper bounds) ---
    eP0, eQ0 = Lin(1, 0), Lin(0, EM02)               # Z^0 energies (EPD dissipative, wave conserved)
    lP0, lQ0 = Lin(), Lin()
    eP1, eQ1 = Lin(), Lin(0, EM02 * w1)              # Z^1(a) = (0, 0, 0, -e^{-1/5} cos th f_Q)
    lP1, lQ1 = Lin(), Lin()
    eP2, eQ2 = Lin(), Lin(0, EM02 * cos2 / 2)        # Z^2(a) = (0, 0, 0, e^{-1/5} cos^2 th f_Q / 2)
    lP2, lQ2 = Lin(), Lin()
    # telescoped order-zero shift components: Z1 at L = 1 (L = -1 equal), Z2 at L = 0 and L = 2 (L = -2 equal)
    T1P, T1Q = Lin(), Lin(0, EM02 / 2)
    T1lP, T1lQ = Lin(), Lin()
    T20P, T20Q = Lin(), Lin(0, EM02 / 4)
    T22P, T22Q = Lin(), Lin(0, EM02 / 8)
    T20lP, T20lQ, T22lP, T22lQ = Lin(), Lin(), Lin(), Lin()
    rd = (cos3 / 6) * iv.exp(eps * w1)               # ||r_d||_{A_s}, r_d = (e^{-eps cos} - 1 + eps cos - eps^2 cos^2/2)/eps^3
    XY = Lin(0, EM02 * rd)                            # Y: total energy e_P^Y + e_Q^Y
    lPY, lQY = Lin(), Lin()
    NP, NQ = iv.mpf(0), iv.mpf(0)                    # background remainder mode-energy sums (A_s weighted)
    intNP, intNQ = iv.mpf(0), iv.mpf(0)              # integrals (for the mean modes)
    gron = iv.mpf(0)                                  # accumulated Gronwall exponent for Y
    Lc_rem = Lin()                                   # Lc: integral part of the remainder
    Lc1_int, Lc2_int = Lin(), Lin()                  # Lc integrals for the order-1 and order-2 coefficient operators
    maxS = {"SP": iv.mpf(0), "SQ": iv.mpf(0)}
    for i in range(N):
        t0 = A + i * h
        t1 = A + (i + 1) * h
        tau0, tau1 = t0 - A, t1 - A
        # coefficient upper bounds on [t0, t1]
        Eh = 2 * E04 / t0
        sn = iv.sin(tau1)                              # sin tau <= sin tau1 (increasing on [0, pi/2])
        cs = iv.cos(tau0)                              # cos tau <= cos tau0
        s2 = iv.mpf(1) if (tau0 <= PI / 4 and tau1 >= PI / 4) else hull(iv.sin(2 * tau0), iv.sin(2 * tau1))
        s2 = nn(s2)
        c2 = nn(hull(abs(iv.cos(2 * tau0)), abs(iv.cos(2 * tau1))))   # |cos 2tau| is monotone on each half
        pi1, dpi1 = pi1_sup(t0, t1) if PI1_VALID else (iv.mpf(1), iv.mpf(1))   # validated sups on [t0, t1]
        Lam = E04 * iv.log(t1 / A)                     # sqrt(pi22'^2 + 4 pi22^2) <= Lam
        dpi22, pi22 = Lam, Lam / 2
        dpi20 = E04 * s2 / (2 * t0)
        pi20 = E04 * (1 - iv.cos(2 * tau1)) / (4 * A)
        dk22, k22 = tau1, tau1 / 2                     # sqrt(k22'^2 + 4 k22^2) <= tau
        # A_s norms of the explicit background pieces
        q1t, q1th = sn * w1, cs * w1
        p1t, p1th, p1 = dpi1 * w1, pi1 * w1, pi1 * w1
        q2t, q2th = dk22 * w2, 2 * k22 * w2
        p2t, p2th, p2 = dpi20 + dpi22 * w2, 2 * pi22 * w2, pi20 + pi22 * w2
        zt = (dk22 + pi1 * sn) * w2                      # zeta_t = q2t + 2 p1 q1t = (k22' - pi1 sin tau) sin 2th
        zth = pi1 * cs + (2 * k22 + pi1 * cs) * w2       # zeta_th = 2 k22 cos 2th + pi1 cos tau (1 + cos 2th)
        a2 = (c2 + w2) / 2                                # ||q1t^2 - q1th^2||_{A_s}, = -(cos 2tau + cos 2th)/2
        # first- and second-order coupling constants (A_s, Cauchy-Schwarz over the pairs)
        BF1 = 2 * Eh * rt(q1t, q1th)
        BGu1, BGw1 = 2 * rt(q1t, q1th), 2 * rt(p1t, p1th)
        al2 = 2 * Eh * a2
        BF2 = 2 * Eh * rt(zt, zth)
        BGu2, BGw2 = 2 * rt(q2t, q2th), 2 * rt(p2t, p2th)
        # --- background remainder bootstrap (A_s weighted), using N <= Bboot inside the eps-small terms ---
        PA = pi1 * w1 + eps * p2 + eps ** 2 * Bboot * (1 + T)          # ||P_hat||_{A_s}
        QtA = q1t + eps * q2t + eps ** 2 * Bboot                        # ||Q_hat_t||
        QthA = q1th + eps * q2th + eps ** 2 * Bboot
        PtA = p1t + eps * p2t + eps ** 2 * Bboot
        PthA = p1th + eps * p2th + eps ** 2 * Bboot
        ex = iv.exp(2 * eps * PA)
        SP = Eh * (2 * PA * ex * (QtA ** 2 + QthA ** 2) + (q2t + eps * Bboot) * (QtA + q1t)
                   + (q2th + eps * Bboot) * (QthA + q1th))
        SQ = 2 * (p2t + eps * Bboot) * QtA + 2 * p1t * (q2t + eps * Bboot) + 2 * (p2th + eps * Bboot) * QthA \
            + 2 * p1th * (q2th + eps * Bboot)
        if BG_TELE:
            # telescoped order-eps^0 parts of the background sources (Fourier modes +-1, +-3 only):
            #   S_P0 = 2 p1 (q1t^2 - q1th^2) + 2 q2t q1t - 2 q2th q1th,  S_Q0 = -2 p2t q1t - 2 p1t q2t + 2 p2th q1th + 2 p1th q2th
            A1P = pi1 * (c2 + iv.mpf(1) / 2) / 2 + dk22 * sn / 2 + k22 * cs
            A3P = pi1 / 4 + dk22 * sn / 2 + k22 * cs
            SP0t = 2 * (w1 * A1P + w3 * A3P)
            SP0s = 2 * (pi1 * w1) * (q1t ** 2 + q1th ** 2) + q2t * 2 * q1t + q2th * 2 * q1th
            A1Q = sn * (dpi20 + dpi22 / 2) + dpi1 * dk22 / 2 + pi22 * cs + pi1 * k22
            A3Q = sn * dpi22 / 2 + dpi1 * dk22 / 2 + pi22 * cs + pi1 * k22
            SQ0t = 2 * (w1 * A1Q + w3 * A3Q)
            SQ0s = 2 * p2t * q1t + 2 * p1t * q2t + 2 * p2th * q1th + 2 * p1th * q2th
            SP = SP + Eh * (SP0t - SP0s)
            SQ = SQ + (SQ0t - SQ0s)
        maxS["SP"] = iv.mpf(max(maxS["SP"].b, SP.b))
        maxS["SQ"] = iv.mpf(max(maxS["SQ"].b, SQ.b))
        NP = NP + h * SP
        NQ = NQ + h * SQ
        intNP = intNP + h * NP
        intNQ = intNQ + h * NQ
        ptA = NP                                        # ||p~_t||, ||p~_th|| <= N_P (mode energies)
        pA = NP + intNP                                 # ||p~||_{A_s} <= N_P + |mean| <= N_P + int N_P
        qtA = NQ
        # remainder coefficients (A_s)
        be_t = qtA + 2 * PA ** 2 * ex * QtA + 2 * (p2 + eps * pA) * QtA + 2 * p1 * (q2t + eps * qtA)
        be_th = qtA + 2 * PA ** 2 * ex * QthA + 2 * (p2 + eps * pA) * QthA + 2 * p1 * (q2th + eps * qtA)
        al3 = 2 * SP                                    # alpha~ = 2 S~_P (same expression)
        # exact coupling at amplitude eps (for the Gronwall factor of Y)
        BF = 2 * Eh * iv.exp(2 * eps * PA) * eps * rt(QtA, QthA)
        BGu, BGw = 2 * eps * rt(QtA, QthA), 2 * eps * rt(PtA, PthA)
        alE = 2 * Eh * iv.exp(2 * eps * PA) * eps ** 2 * (QtA ** 2 + QthA ** 2)
        # --- hierarchy ---
        # Z^0: eP0, eQ0 constant; lP0 grows
        lP0 = lP0 + eP0 * h
        lQ0 = lQ0 + eQ0 * h
        # Z^1, Z^2 by shift components (order-zero amplitudes per coefficient mode l)
        cBF1 = 2 * Eh * rt(sn / 2, cs / 2)
        cBGu1 = 2 * rt(sn / 2, cs / 2)
        cBGw1 = 2 * rt(dpi1 / 2, pi1 / 2)
        cal2_0, cal2_2 = 2 * Eh * c2 / 2, 2 * Eh / 4
        cBF2_0 = 2 * Eh * pi1 * cs
        cBF2_2 = 2 * Eh * rt((dk22 + pi1 * sn) / 2, (2 * k22 + pi1 * cs) / 2)
        cBGu2_2 = 2 * rt(dk22 / 2, k22)
        cBGw2_0 = 2 * dpi20
        cBGw2_2 = 2 * rt(dpi22 / 2, pi22)
        T1P = T1P + eQ0 * (h * cBF1)
        T1Q = T1Q + (eP0 * cBGu1 + eQ0 * cBGw1) * h
        T1lP = T1lP + T1P * h
        T1lQ = T1lQ + T1Q * h
        T20P = T20P + (T1Q * (2 * cBF1) + lP0 * cal2_0 + eQ0 * cBF2_0) * h
        T20Q = T20Q + ((T1P * cBGu1 + T1Q * cBGw1) * 2 + eQ0 * cBGw2_0) * h
        T22P = T22P + (T1Q * cBF1 + lP0 * cal2_2 + eQ0 * cBF2_2) * h
        T22Q = T22Q + (T1P * cBGu1 + T1Q * cBGw1 + eP0 * cBGu2_2 + eQ0 * cBGw2_2) * h
        T20lP, T20lQ = T20lP + T20P * h, T20lQ + T20Q * h
        T22lP, T22lQ = T22lP + T22P * h, T22lQ + T22Q * h
        # order-s energies: sum over shifts of c_|L| times the component bound (c_0 = 1)
        eP1, eQ1, lP1, lQ1 = T1P * (2 * w1), T1Q * (2 * w1), T1lP * (2 * w1), T1lQ * (2 * w1)
        eP2, eQ2 = T20P + T22P * (2 * w2), T20Q + T22Q * (2 * w2)
        lP2, lQ2 = T20lP + T22lP * (2 * w2), T20lQ + T22lQ * (2 * w2)
        # sources of Y: C1 Z2 + C2 Z1 + C3~ Z0 + eps (C2 Z2 + C3~ Z1) + eps^2 C3~ Z2
        def C1(eP, eQ, lP):
            return eQ * BF1 + (eP * BGu1 + eQ * BGw1)

        def C2(eP, eQ, lP):
            return eQ * BF2 + lP * al2 + (eP * BGu2 + eQ * BGw2)

        def C3(eP, eQ, lP):
            return lP * al3 + eQ * (2 * Eh * rt(be_t, be_th)) + (eP * (2 * rt(qtA, qtA)) + eQ * (2 * rt(ptA, ptA)))

        _dg = os.environ.get("S_DIAG", "")
        _z = lambda tag: 0 if tag in _dg.split(",") else 1
        # telescoped products: C1 (modes +-1) on Z2 (shifts 0, +-2) lands on shifts 1, 3; C2 (0, +-2) on Z1 (+-1) on 1, 3
        u0, u2 = 2 * w1, 2 * (w1 + w3)
        C1t = (T20Q * u0 + T22Q * u2) * cBF1 + (T20P * u0 + T22P * u2) * cBGu1 + (T20Q * u0 + T22Q * u2) * cBGw1
        C2t = (T1Q * cBF2_0 + T1lP * cal2_0 + T1Q * cBGw2_0) * (2 * w1) \
            + (T1Q * cBF2_2 + T1lP * cal2_2 + T1P * cBGu2_2 + T1Q * cBGw2_2) * (2 * (w1 + w3))
        src = C1t * _z("C1Z2") + C2t * _z("C2Z1") + C3(eP0, eQ0, lP0) * _z("C3Z0") \
            + (C2(eP2, eQ2, lP2) + C3(eP1, eQ1, lP1)) * eps + C3(eP2, eQ2, lP2) * eps ** 2
        kap = iv.mpf(max(BGu.b, (BF + BGw).b)) + (tau1) * alE
        gron = gron + h * kap
        XY = (XY + src * h) * iv.exp(h * kap)
        lPY = lPY + XY * h
        lQY = lQY + XY * h
        # Lc integrand remainder (all but the Psi_0 Y term, which is mean Y_u(c)): t <= t1
        Eh2 = Eh * iv.exp(2 * eps * PA)
        def Psi1(eP, eQ, lP):
            return (eP * rt(p1t, p1th) + eQ * (Eh * rt(q1t, q1th))) * (2 * t1)

        def Psi2(eP, eQ, lP):
            return (eP * rt(p2t, p2th) + eQ * (Eh * rt(zt, zth)) + lP * (Eh * (1 + c2 * w2) / 2)) * (2 * t1)

        def Psi3(eP, eQ, lP):
            dl3 = Eh * (2 * PA * ex * (QtA ** 2 + QthA ** 2) + (q2t + eps * qtA) * (QtA + q1t)
                        + (q2th + eps * qtA) * (QthA + q1th))
            return (eP * rt(ptA, ptA) + eQ * (Eh * rt(be_t, be_th)) + lP * dl3) * (2 * t1)

        psiY = XY * (2 * t1 * eps * (rt(PtA, PthA) + Eh2 * rt(QtA, QthA))) + lPY * (2 * t1 * Eh2 * eps ** 2 * (QtA ** 2 + QthA ** 2))
        Lc1_int = Lc1_int + Psi1(eP0, eQ0, lP0) * h
        Lc2_int = Lc2_int + (Psi1(eP1, eQ1, lP1) + Psi2(eP0, eQ0, lP0)) * h
        Lc_rem = Lc_rem + (Psi1(eP2, eQ2, lP2) + Psi2(eP1, eQ1, lP1) + Psi3(eP0, eQ0, lP0)
                           + (Psi2(eP2, eQ2, lP2) + Psi3(eP1, eQ1, lP1)) * eps + Psi3(eP2, eQ2, lP2) * eps ** 2 + psiY) * h
    boot_ok = bool(NP.b < Bboot.a and NQ.b < Bboot.a)
    # ---------------- readouts at t = c (tau = pi/2: sin = 1, cos = 0) ----------------
    Ehc = 2 * E04 / C
    q1t_c, q1th_c = w1, iv.mpf(0)
    pc, pdc = (iv.mpf("0.1588418"), iv.mpf("0.7868188")) if PI1_VALID else (iv.mpf(1), iv.mpf(1))  # upper bounds of |pi1(c)|, |pi1'(c)| (s_hiband constants)
    p1t_c, p1th_c, p1_c = pdc * w1, pc * w1, pc * w1
    Lamc = E04 * iv.log(C / A)
    pi20c, dpi20c = E04 * (1 - iv.cos(2 * T)) / (4 * A), E04 * 0 / C
    p2t_c, p2th_c = dpi20c + Lamc * w2, Lamc * w2
    p2_c = pi20c + Lamc / 2 * w2
    q2t_c, q2th_c = T * w2, T * w2
    zt_c = (T + 1) * w2
    zth_c = (T) * w2
    eY = XY                                           # e_P^Y, e_Q^Y <= XY
    # OP: ||Y_u(c)||_{H^{s+1}} <= sqrt(lPY^2 + eY^2)  (linear forms: bound by sum)
    OP = lPY + eY
    # OQ: e^{P_h(c)} [e^{p} w^Y + E1 w2 + E2 w1 + E3~ w0 + eps (E2 w2 + E3~ w1) + eps^2 E3~ w2], in H^{s+1}
    ePhc = E02 * iv.sqrt(A / C)
    PAn = pc * w1n + eps * (pi20c + Lamc / 2 * w2n) + eps ** 2 * (NP + intNP) * 2
    E1n = pc * w1n
    E2n = pi20c + Lamc / 2 * w2n + cos2n / 2
    pAn = (NP + intNP) * 2
    E3n = pAn + (pi20c + Lamc / 2 * w2n + eps * pAn) * (PAn + pc * w1n) / 2 + PAn ** 3 * iv.exp(eps * PAn) / 6
    wn = lambda eQ, lQ: lQ + eQ
    OQ = (wn(eY, lQY) * iv.exp(eps * PAn) + wn(eQ2, lQ2) * E1n + wn(eQ1, lQ1) * E2n + wn(eQ0, lQ0) * E3n
          + (wn(eQ2, lQ2) * E2n + wn(eQ1, lQ1) * E3n) * eps + wn(eQ2, lQ2) * (E3n * eps ** 2)) * ePhc
    # Rc: Phi_eps Y + Phi1 Z2 + Phi2 Z1 + Phi3~ Z0 + eps(Phi2 Z2 + Phi3~ Z1) + eps^2 Phi3~ Z2
    PAc = PA
    exc = iv.exp(2 * eps * PAc)
    QtAc = q1t_c + eps * q2t_c + eps ** 2 * NQ
    QthAc = q1th_c + eps * q2th_c + eps ** 2 * NQ
    PtAc = p1t_c + eps * p2t_c + eps ** 2 * NP
    PthAc = p1th_c + eps * p2th_c + eps ** 2 * NP

    def Phi1(eP, eQ, lP):
        return (eP * rt(p1t_c, p1th_c) + eQ * (Ehc * rt(q1t_c, q1th_c))) * (2 * C)

    def Phi2(eP, eQ, lP):
        return (eP * rt(p2t_c, p2th_c) + eQ * (Ehc * rt(zt_c, zth_c)) + lP * (2 * Ehc * 0)) * (2 * C)

    be_tc = NQ + 2 * PAc ** 2 * exc * QtAc + 2 * (p2_c + eps * (NP + intNP)) * QtAc + 2 * p1_c * (q2t_c + eps * NQ)
    be_thc = NQ + 2 * PAc ** 2 * exc * QthAc + 2 * (p2_c + eps * (NP + intNP)) * QthAc + 2 * p1_c * (q2th_c + eps * NQ)
    ga3 = 2 * Ehc * (2 * PAc * exc * QtAc * QthAc + (q2t_c + eps * NQ) * QthAc + q1t_c * (q2th_c + eps * NQ))

    def Phi3(eP, eQ, lP):
        return (eP * rt(NP, NP) + eQ * (Ehc * rt(be_tc, be_thc)) + lP * ga3) * (2 * C)

    PhiY = eY + eY * (2 * C * eps * (rt(PtAc, PthAc) + Ehc * exc * rt(QtAc, QthAc))) \
        + lPY * (2 * C * Ehc * exc * 2 * eps ** 2 * QtAc * QthAc)
    # telescoped readout products at c: Phi1 (modes +-1) on Z2 (0, +-2) -> shifts 1, 3; Phi2 (+-2) on Z1 (+-1) -> 1, 3;
    # Phi1 on Z1 -> shifts 0, 2
    rP1 = rt(pdc / 2, pc / 2)
    Phi1t_Z2 = ((T20P * (2 * w1) + T22P * (2 * (w1 + w3))) * rP1 + (T20Q * (2 * w1) + T22Q * (2 * (w1 + w3))) * (Ehc / 2)) * (2 * C)
    Phi2t_Z1 = (T1P * (2 * (w1 + w3) * rt(Lamc / 2, Lamc / 2)) + T1Q * (2 * (w1 + w3) * Ehc * rt((T + 1) / 2, T / 2))) * (2 * C)
    Phi1t_Z1 = (T1P * (2 * (1 + w2)) * rP1 + T1Q * (2 * (1 + w2)) * (Ehc / 2)) * (2 * C)
    Rc = PhiY + Phi1t_Z2 + Phi2t_Z1 + Phi3(eP0, eQ0, lP0) \
        + (Phi2(eP2, eQ2, lP2) + Phi3(eP1, eQ1, lP1)) * eps + Phi3(eP2, eQ2, lP2) * eps ** 2
    if os.environ.get("S_DIAG_RC"):
        print(json.dumps({"Rc_terms_tele": {"PhiY": float(PhiY.norm().b), "Phi1tZ2": float(Phi1t_Z2.norm().b), "Phi2tZ1": float(Phi2t_Z1.norm().b),
                          "Phi3Z0": float(Phi3(eP0, eQ0, lP0).norm().b), "OQ": float(OQ.norm().b), "OP": float(OP.norm().b)},
                          "Rc_terms": {"PhiY": float(PhiY.norm().b), "Phi1Z2": float(Phi1(eP2, eQ2, lP2).norm().b),
                          "Phi2Z1": float(Phi2(eP1, eQ1, lP1).norm().b), "Phi3Z0": float(Phi3(eP0, eQ0, lP0).norm().b)},
                          "NP": float(NP.b), "NQ": float(NQ.b), "XY": XY.js(), "eP2": eP2.js(), "eQ2": eQ2.js()}), flush=True)
    # Ra: -2a e^{1/5} r_a f_Q, r_a = cos th (e^{eps cos} - 1 - eps cos)/eps^2; ||r_a||_{A_s} <= cos3/2 + eps w1^4 e^{eps w1}/6
    ra = cos3 / 2 + eps * w1 ** 4 * iv.exp(eps * w1) / 6
    Ra = Lin(0, 2 * A * E02 * ra)
    # Lc: |mean Y_u(c)| + integral part; mean bounded by L2, and L2 <= H^s
    Lc = lPY + Lc_rem
    forms = {"OP": OP, "OQ": OQ, "Rc": Rc, "Ra": Ra, "Lc": Lc}
    M = sigma_max(list(forms.values()))
    # operator bounds of the Taylor coefficients R1 and R2 themselves (same readouts, one order lower)
    f1 = {"OP": lP1 + eP1, "OQ": (wn(eQ1, lQ1) + wn(eQ0, lQ0) * E1n) * ePhc, "Rc": eP1 + Phi1(eP0, eQ0, lP0),
          "Ra": Lin(2 * A * w1, 2 * A * E02 * w1), "Lc": lP1 + Lc1_int}
    f2 = {"OP": lP2 + eP2, "OQ": (wn(eQ2, lQ2) + wn(eQ1, lQ1) * E1n + wn(eQ0, lQ0) * E2n) * ePhc,
          "Rc": eP2 + Phi1t_Z1 + Phi2(eP0, eQ0, lP0), "Ra": Lin(0, 2 * A * E02 * cos2), "Lc": lP2 + Lc2_int}
    if s == 0:
        _LC0[(eps0, N)] = (forms["Lc"], f1["Lc"], f2["Lc"])
    elif LC0:
        # Lc is a scalar reading: |Lc(f)| <= C0 ||f||_{L2} <= C0 ||f||_{H^s}, so the order-zero Lc forms bound it at order s
        if (eps0, N) not in _LC0:
            run(0, eps0, N)
        forms["Lc"], f1["Lc"], f2["Lc"] = _LC0[(eps0, N)]
        M = sigma_max(list(forms.values()))
    rho1 = sigma_max(list(f1.values()))
    rho2 = sigma_max(list(f2.values()))
    return {"s": s if K1 is None else f"3_highband_K1_{K1}", "eps0": eps0, "N": N, "M_upper": float(M.b),
            "R1_norm_upper": float(rho1.b), "R2_norm_upper": float(rho2.b),
            "bootstrap_closed": boot_ok,
            "bootstrap_bound": float(Bboot.a), "NP_c": float(NP.b), "NQ_c": float(NQ.b),
            "max_source_SP": float(maxS["SP"].b), "max_source_SQ": float(maxS["SQ"].b),
            "gronwall_exponent_Y": float(gron.b),
            "energies_at_c": {"Z0": [eP0.js(), eQ0.js()], "Z1": [eP1.js(), eQ1.js()], "Z2": [eP2.js(), eQ2.js()],
                              "Y_total": XY.js(), "lPY": lPY.js()},
            "channels": {k: v.js() for k, v in forms.items()},
            "channel_norms": {k: float(v.norm().b) for k, v in forms.items()}}


def main(out, N=400, s=3, epss=("3e-4", "1e-4")):
    t0 = time.time()
    rows = []
    for e in epss:
        r = run(s, e, N)
        r["weights"] = {"w1": float(cl(1, s).b), "w2": float(cl(2, s).b), "w3": float(cl(3, s).b),
                        "w1n": float(cl(1, s + 1).b), "w2n": float(cl(2, s + 1).b)}
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("s", "eps0", "M_upper", "R1_norm_upper", "R2_norm_upper", "bootstrap_closed", "NP_c", "NQ_c", "weights")}), flush=True)
    json.dump({"doc": __doc__.split("\n\n")[0], "rows": rows, "wall_s": time.time() - t0}, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    N = int(a[2]) if len(a) > 2 else 400
    s = int(a[3]) if len(a) > 3 else 3
    epss = a[4:] if len(a) > 4 else ("3e-4", "1e-4")
    main(a[1], N, s, epss)
