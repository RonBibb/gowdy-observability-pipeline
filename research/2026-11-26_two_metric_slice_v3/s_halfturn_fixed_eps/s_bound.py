"""Route S, S-a: a proved bound ||R(eps) - R0 - eps R1 - eps^2 R2|| <= M eps^3, uniform in frequency, for 0 < eps <= eps0.

The derivation is DERIVATION_S.md sections 2-5. Every constant is evaluated in outward-rounded interval arithmetic
(mpmath.iv); the time integrals are majorized on N subintervals of [a, c] (piecewise-constant upper bounds of every
coefficient, energies taken at the right endpoint, which is rigorous because every bound is nondecreasing in t).

Order s = 0: velocity L2; OP, OQ in H^1; Rc, Ra in L2; Lc scalar (wave-4 norms).
Order s = 3: velocity H^3; OP, OQ in H^4; Rc, Ra in H^3; Lc scalar (T1's norms). Coefficients are then measured in the
weighted Wiener algebra A_s (sum of (1 + |l|)^s |g_l|), which bounds multiplication on H^s:
||g h||_{H^s} <= ||g||_{A_s} ||h||_{H^s}, because <k> <= <k - l> (1 + |l|).

Every quantity is a linear form c_P ||f_P|| + c_Q ||f_Q|| with nonnegative interval coefficients; M is the largest
singular value of the 5 x 2 matrix of channel forms (monotone in nonnegative entries), evaluated at upper endpoints.

usage: python -B s_bound.py OUT.json [N] [eps0 ...]
"""
import json
import sys
import time

from mpmath import iv, mpf

iv.dps = 30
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


def run(s, eps0, N, K1=None):
    """Returns the bound and every intermediate constant for order s and amplitude range (0, eps0].

    K1 given (high-band version, s = 3): the weight <k>^3 is replaced by omega(k) = max(<k>, K1/2)^3, for which
    omega(k) <= (1 + 2|l|/K1)^3 omega(k - l); coefficients are then measured with weights (1 + 2|l|/K1)^3. For inputs
    supported in |k| >= K1, ||Omega f|| = ||f||_{H^3}, and every order-three reading norm is <= its Omega norm, so the
    result bounds the order-three remainder on the high band |k| >= K1."""
    eps = iv.mpf(eps0)
    if K1 is None:
        w1, w2, w3 = iv.mpf(2) ** s, iv.mpf(3) ** s, iv.mpf(4) ** s      # A_s norms of e^{+-i th}, e^{+-2i th}, e^{+-3i th}
        w1n, w2n = iv.mpf(2) ** (s + 1), iv.mpf(3) ** (s + 1)              # A_{s+1} (OQ readout in H^{s+1})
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
        pi1, dpi1 = iv.mpf(1), iv.mpf(1)              # |pi_1|, |pi_1'| <= 1 (EPD energy)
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
        # Z^1
        eP1 = eP1 + eQ0 * (h * BF1)
        eQ1 = eQ1 + (eP0 * BGu1 + eQ0 * BGw1) * h
        lP1 = lP1 + eP1 * h
        lQ1 = lQ1 + eQ1 * h
        # Z^2
        eP2 = eP2 + (eQ1 * BF1 + lP0 * al2 + eQ0 * BF2) * h
        eQ2 = eQ2 + (eP1 * BGu1 + eQ1 * BGw1 + eP0 * BGu2 + eQ0 * BGw2) * h
        lP2 = lP2 + eP2 * h
        lQ2 = lQ2 + eQ2 * h
        # sources of Y: C1 Z2 + C2 Z1 + C3~ Z0 + eps (C2 Z2 + C3~ Z1) + eps^2 C3~ Z2
        def C1(eP, eQ, lP):
            return eQ * BF1 + (eP * BGu1 + eQ * BGw1)

        def C2(eP, eQ, lP):
            return eQ * BF2 + lP * al2 + (eP * BGu2 + eQ * BGw2)

        def C3(eP, eQ, lP):
            return lP * al3 + eQ * (2 * Eh * rt(be_t, be_th)) + (eP * (2 * rt(qtA, qtA)) + eQ * (2 * rt(ptA, ptA)))

        src = C1(eP2, eQ2, lP2) + C2(eP1, eQ1, lP1) + C3(eP0, eQ0, lP0) \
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
    p1t_c, p1th_c, p1_c = w1, w1, w1                 # |pi1(c)|, |pi1'(c)| <= 1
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
    PAn = w1n + eps * (pi20c + Lamc / 2 * w2n) + eps ** 2 * (NP + intNP) * (w1n / w1 if s > 0 else 2)
    E1n = w1n
    E2n = pi20c + Lamc / 2 * w2n + cos2n / 2
    pAn = (NP + intNP) * (w1n / w1 if s > 0 else 2)
    E3n = pAn + (pi20c + Lamc / 2 * w2n + eps * pAn) * (PAn + w1n) / 2 + PAn ** 3 * iv.exp(eps * PAn) / 6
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
    Rc = PhiY + Phi1(eP2, eQ2, lP2) + Phi2(eP1, eQ1, lP1) + Phi3(eP0, eQ0, lP0) \
        + (Phi2(eP2, eQ2, lP2) + Phi3(eP1, eQ1, lP1)) * eps + Phi3(eP2, eQ2, lP2) * eps ** 2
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
          "Rc": eP2 + Phi1(eP1, eQ1, lP1) + Phi2(eP0, eQ0, lP0), "Ra": Lin(0, 2 * A * E02 * cos2), "Lc": lP2 + Lc2_int}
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


def main(out, N=400, epss=("1e-3", "3e-4", "1e-4")):
    t0 = time.time()
    res = {"doc": __doc__.split("\n\n")[0], "iv_dps": iv.dps, "rows": []}
    for s, K1 in ((0, None), (3, None), (3, 32), (3, 64), (3, 128), (3, 256)):
        for e in epss:
            r = run(s, e, N, K1)
            res["rows"].append(r)
            print(json.dumps({k: r[k] for k in ("s", "eps0", "N", "M_upper", "R1_norm_upper", "R2_norm_upper", "bootstrap_closed",
                                                 "NP_c", "NQ_c", "gronwall_exponent_Y", "channel_norms")}), flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    N = int(a[2]) if len(a) > 2 else 400
    epss = a[3:] if len(a) > 3 else ("1e-3", "3e-4", "1e-4")
    main(a[1], N, epss)
