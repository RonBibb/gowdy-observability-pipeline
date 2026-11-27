"""Explicit constants on the primary background (route 1, v2 follow-up).

For the near-vertical background (K, v* = 1/2, a, P_h(a), delay d, amplitude eps), with outward-rounded intervals:
 1. C_m, m = 0..s_max: ||f||_{H^m} <= C_m (||V(c)||_{H^{m+1}} + ||dlambda_th(c)||_{H^m}) for every f in H^m with V(a) = 0
    (prop:ernst-node-metrics made explicit by the level-m argument recorded in NOTES.md).
 2. The variation of the observation derivative on an H^s velocity ball at fixed initial position, and the radius r_NL
    where it stays below b/2 = 1/(2 C_s).
 3. The tail-region radius (delta - ||Z_bg(tau0)||_{H^3})/a.
 4. The constants of the composed statement.

Weights: w_m(j) = ((|j| + sqrt(j^2+4))/2)^m = sup_l (<l+j>/<l>)^m. B^m = weighted Wiener algebra with these weights:
submultiplicative, preserved by transport, and ||phi u||_{H^m} <= ||phi||_{B^m} ||u||_{H^m}.
H^s algebra constant (s >= 1): ||fg||_{H^s} <= M_s ||f||_{H^s} ||g||_{H^s}, M_s = 2^s (sum_k <k>^{-2s})^{1/2}.

Usage: python -B explicit_constants.py > explicit_constants.json
"""
import json
import math
import sys
import time
from fractions import Fraction

import mpmath

from nv_certificate import hs_norm_Y_parts, leading_s0_x
from r1_common import Bessel0Series, delta_s, down, iv, ivq, ivstr, up


def w(m, j):
    j = abs(int(j))
    return ((iv.mpf(j) + iv.sqrt(iv.mpf(j * j + 4))) / 2) ** m


def tau_comm(m, K, L0=2000):
    """sup over integers l of |<l-K>^m - <l>^m| / <l>^{m-1}: the commutator constant of <D>^m with the exact circle
    direction (-sin K th, cos K th) (complex form i e^{iK th}); for |l| >= L0 the mean value theorem bounds the ratio
    by m K (1 + K/L0)^{m-1}."""
    best = iv.mpf(0)
    for l in range(-L0, L0 + 1):
        r = abs((1 + iv.mpf(l - K) ** 2) ** (iv.mpf(m) / 2) - (1 + iv.mpf(l) ** 2) ** (iv.mpf(m) / 2)) / \
            (1 + iv.mpf(l) ** 2) ** (iv.mpf(m - 1) / 2)
        best = iv.mpf(max(best.b, r.b))
    tail = m * K * (1 + iv.mpf(K) / L0) ** (m - 1)
    return iv.mpf(max(best.b, tail.b))


def mu_mult(m, K, L0=2000):
    """H^m multiplier norm of u -> u (-sin K th, cos K th) for real u: sup_l ((<l+K>^{2m} + <l-K>^{2m})/(2<l>^{2m}))^{1/2};
    for |l| >= L0 the ratio is at most (1 + K/L0)^m."""
    best = iv.mpf(0)
    for l in range(0, L0 + 1):
        r = iv.sqrt(((1 + iv.mpf(l + K) ** 2) ** m + (1 + iv.mpf(l - K) ** 2) ** m) / (2 * (1 + iv.mpf(l) ** 2) ** m))
        best = iv.mpf(max(best.b, r.b))
    tail = (1 + iv.mpf(K) / L0) ** m
    return iv.mpf(max(best.b, tail.b))


def c_sob(s, N=4000):
    tot = iv.mpf(1)
    for k in range(1, N + 1):
        tot += 2 / (1 + iv.mpf(k) ** 2) ** s
    tot += iv.mpf([0, 1]) * 2 / ((2 * s - 1) * iv.mpf(N) ** (2 * s - 1))
    return iv.sqrt(tot)


def M_alg(s):
    return iv.mpf(2) ** s * c_sob(s)


class Background:
    def __init__(self, K, a, ph, eps, delay):
        self.K, self.a_q, self.ph_q, self.eps_q = K, Fraction(a), Fraction(ph), Fraction(eps)
        self.a = ivq(a)
        self.eps = ivq(eps)
        self.quarter = delay == "quarter"
        self.d = iv.pi / (4 * K) if self.quarter else ivq(Fraction(delay))
        self.c = self.a + self.d
        self.eph = iv.exp(ivq(ph))
        self.ep0 = self.eph * iv.sqrt(self.a)
        self.lg = iv.log(self.c / self.a)
        ser = Bessel0Series(self.a_q, K, 1, 0, L=90)
        self.p_c, self.dp_c = ser.eval(self.d)
        self.A = self.c * K * self.p_c
        self.B = K * self.ep0 * iv.sqrt(self.c) * iv.cos(K * self.d)
        self.S = self.A ** 2 + self.B ** 2
        self.D = self.A ** 2 - self.B ** 2
        self.mL = iv.mpf(min(abs(self.A).a, abs(self.B).a))
        if self.quarter:
            self.s0 = iv.mpf(up(abs(self.D) / self.S))
        else:
            self.s0 = iv.mpf(leading_s0_x(self.A, self.B, K, self.d)["certified_bound"])
        self._rstar = {}

    def rstar(self, m):
        """rho_m <= eps^2 r*_m on [a, c] for the B^m norm of the remainder (sum over the four Riemann variables)."""
        if m in self._rstar:
            return self._rstar[m]
        K, e, c, a = self.K, self.eps, self.c, self.a
        wK = w(m, K)
        Ba = c * K * wK
        Bb = K * self.ep0 * iv.sqrt(c) * wK
        F0 = 2 * Bb ** 2 + 2 * Ba * Bb
        F1 = 2 * Bb + Ba
        F2 = iv.mpf(1) / 2
        r_a = 2 * a * K * self.eph * wK * (iv.exp(e * wK) - 1) / e   # rho(a)/eps^2 (initial e^{eps cos K th} - 1 in Y)
        g = r_a + F0 * self.lg
        r_try = iv.mpf(up(g * iv.exp((1 + e * F1) * self.lg)) * 1.001)
        kap = 1 + e * F1 + F2 * e ** 2 * r_try
        r_bound = g * iv.exp(kap * self.lg)
        assert r_bound.b < r_try.a, "B^m bootstrap does not close"
        self._rstar[m] = r_try
        return r_try

    def level(self, m):
        """Multiplier and commutator bounds at Sobolev level m (B^m norms)."""
        K, e, c, a, d = self.K, self.eps, self.c, self.a, self.d
        rho = e ** 2 * self.rstar(m)
        wK = w(m, K)
        out = {"rho": rho}
        vbar = e * c * K * wK + rho / 2
        xbar = e * K * self.ep0 * iv.sqrt(c) * wK + rho / 2
        m_om = e * K * self.eph * wK + rho / (2 * a)          # sup_t ||X/t||, ||Y/t||
        E11 = 2 * xbar ** 2 + 2 * xbar ** 2
        E12 = 2 * vbar * xbar + 2 * vbar * xbar
        E21 = xbar
        E22 = vbar + vbar ** 2 + vbar ** 2 + xbar ** 2 + xbar ** 2
        EF = iv.sqrt(E11 ** 2 + E12 ** 2 + E21 ** 2 + E22 ** 2)
        m_M0 = (iv.mpf(1) / 4 + EF) / a ** 2
        Km = 2 * iv.sqrt(2) * m_om + d * m_M0
        out.update(vbar=vbar, xbar=xbar, m_om=m_om, m_M0=m_M0, K=Km)
        # at c
        vc = e * c * abs(self.dp_c) * wK + rho / 2
        wc = e * c * K * abs(self.p_c) * wK + rho / 2
        xc = e * K * self.ep0 * iv.sqrt(c) * abs(iv.sin(K * d)) * wK + rho / 2
        yc = e * K * self.ep0 * iv.sqrt(c) * abs(iv.cos(K * d)) * wK + rho / 2
        L1, L2 = abs(self.A) * wK, abs(self.B) * wK
        dl = abs(self.D) / self.S
        w2K = w(m, 2 * K)
        assert (dl * w2K).b < 1
        invL2 = (2 / self.S) / (1 - dl * w2K)
        eta = (2 * e * (L1 + L2) * (rho / 2) + 2 * (rho / 2) ** 2) * invL2 / e ** 2
        assert eta.b < 1
        Inv = (1 / e) * iv.sqrt(2 / self.S) / iv.sqrt(1 - dl * w2K) / iv.sqrt(1 - eta)
        nu1 = (e * L1 + rho / 2) * Inv
        nu2 = (e * L2 + rho / 2) * Inv
        Nnu_crude = iv.sqrt(nu1 ** 2 + nu2 ** 2)
        # nu = nu_c + nu_p with nu_c = (-sin K th, cos K th): eps L_i Inv = (circle component) * (A or B)/sqrt(S/2) * F,
        # F = (1 - (D/S) cos 2K th)^{-1/2} (1 + eta)^{-1/2}; ||F - 1|| <= (F1 - 1) F2 + (F2 - 1) in B^m.
        F1m1 = 1 / iv.sqrt(1 - dl * w2K) - 1
        F2 = 1 / iv.sqrt(1 - eta)
        Fm1 = F1m1 * F2 + (F2 - 1)
        hS = iv.sqrt(self.S / 2)
        nup1 = wK * (abs(self.A) / hS * Fm1 + abs(abs(self.A) / hS - 1)) + (rho / 2) * Inv
        nup2 = wK * (abs(self.B) / hS * Fm1 + abs(abs(self.B) / hS - 1)) + (rho / 2) * Inv
        Np = iv.sqrt(nup1 ** 2 + nup2 ** 2)
        mu = mu_mult(m, K)
        Nnu = iv.mpf(min(Nnu_crude.b, (mu + Np).b))
        comm = iv.mpf(min((m * Nnu_crude).b, (tau_comm(m, K) + m * Np).b)) if m >= 1 else iv.mpf(0)
        m_invU = c * Inv
        m_Ut = iv.sqrt((iv.mpf(1) / 2 + vc) ** 2 + xc ** 2) / c
        m_omt_c, m_omth_c = xc / c, yc / c
        qmax = iv.mpf(max(1.0, up(1 / d)))
        coef_x = qmax + Nnu * m_invU * m_Ut * (1 + m_omth_c) + 1 / (2 * c) + m_omt_c
        coef_y = Nnu * m_invU / (2 * c)
        Ym = iv.mpf(max(coef_x.b, coef_y.b))
        out.update(vc=vc, wc=wc, xc=xc, yc=yc, Nnu=Nnu, Np=Np, comm=comm, m_invU=m_invU, m_Ut=m_Ut, Y=Ym, eta=eta, Inv=Inv)
        return out

    def level0_sup(self):
        """Level 0 with exact L^2 multiplier norms (sup norms): |nu| = 1, sup|1/U_th(c)| = 1/min|U_th(c)|, as in nv_certificate."""
        K, e, c, a, d = self.K, self.eps, self.c, self.a, self.d
        rs = e ** 2 * self.rstar(0)
        vbar = e * c * K + rs / 2
        xbar = e * K * self.ep0 * iv.sqrt(c) + rs / 2
        pm = iv.mpf([-1, 1])
        from r1_common import Mt_norm
        D0 = Mt_norm(iv.mpf(1) / 2 + pm * vbar, pm * vbar, pm * xbar, pm * xbar) / a ** 2
        D1 = 2 * e * K * self.eph + iv.sqrt(2) * rs / a
        mU = e * (self.mL - e * self.rstar(0) / 2) / c
        Ut = (iv.mpf(1) / 2 + vbar + xbar) / c
        om = xbar / c
        qmax = iv.mpf(max(1.0, up(1 / d)))
        coef_x = qmax + Ut * (1 + om) / mU + 1 / (2 * c) + om
        coef_y = 1 / (2 * c * mU)
        return {"K": D1 + d * D0, "Y": iv.mpf(max(coef_x.b, coef_y.b)), "Nnu": iv.mpf(1), "rho": rs,
                "m_invU": 1 / mU, "eta": iv.mpf(0)}

    def linear_constants(self, s_max=3):
        e = self.eps
        r0 = self.rstar(0)
        s2d = self.s0 + 2 * e * r0 / self.mL
        assert s2d.b < 1
        kfree = iv.mpf(down(iv.sqrt((1 - s2d) / 2)))
        res, Gam = [], None
        for m in range(s_max + 1):
            try:
                L = self.level0_sup() if m == 0 else self.level(m)
            except AssertionError:
                res.append({"m": m, "certified": False, "reason": "B^m expansion of 1/|U_th(c)| or the remainder bound fails"})
                break
            G = 2 * iv.exp(2 * L["K"] * self.d)
            kap = kfree - (G - 2)
            if not kap.a > 0:
                res.append({"m": m, "certified": False, "kappa_m": ivstr(kap)})
                break
            if m == 0:
                Gam = G * L["Y"] / kap
            else:
                Gam = (G * L["Y"] + (1 + kfree) * L["comm"] * Gam) / kap
            C = iv.sqrt(self.c / self.a) * G * (Gam + L["Y"])
            res.append({"m": m, "certified": True, "C_m_upper": up(C), "eps_times_C_m_upper": up(e * C),
                        "kappa_m_lower": down(kap), "K_m_upper": up(L["K"]), "G_m_upper": up(G),
                        "Y_m_upper": up(L["Y"]), "N_nu_upper": up(L["Nnu"]), "Gamma_m_upper": up(Gam),
                        "commutator_coefficient_upper": up(L["comm"]) if m >= 1 else 0.0,
                        "rho_m_upper": up(L["rho"]), "m_invU_times_eps_upper": up(e * L["m_invU"]),
                        "eta_upper": up(L["eta"])})
        return {"kappa_free_lower": float(kfree.a), "s_2d_upper": up(s2d), "levels": res}

    def nonlinear(self, s, Cs, r):
        """Variation of the observation derivative per unit ||h||_{H^s} on the ball ||f - f_b||_{H^s} <= r."""
        K, e, c, a = self.K, self.eps, self.c, self.a
        Ms = M_alg(s)
        rho = e ** 2 * self.rstar(s)
        wK = w(s, K)
        alpha = e * c * K * wK + rho
        beta = e * K * self.ep0 * iv.sqrt(c) * wK + rho
        L1 = iv.sqrt(4 * beta ** 2 + 2 * alpha ** 2)
        L2 = iv.sqrt(6) * Ms
        lg, ca = self.lg, self.c / self.a
        Psi0 = iv.sqrt(2) * a
        D0 = iv.sqrt(2) * a * ivq(r)
        Dstar = iv.mpf(up(2 * D0 * iv.exp((1 + L1) * lg)))
        Dmax = D0 * iv.exp((1 + L1 + Ms / iv.sqrt(2) * Dstar) * lg)
        assert Dmax.b < Dstar.a, "state-difference bootstrap does not close"
        Psimax = Psi0 * iv.exp((1 + L1 + L2 * Dmax) * lg)
        Ximax = L2 * Dmax * Psimax * lg * iv.exp((1 + L1) * lg)
        dPmax = lg * Psimax / iv.sqrt(2)
        dPdiff = lg * Ximax / iv.sqrt(2)
        DPmax = lg * Dmax / iv.sqrt(2)
        EP = (iv.exp(Ms * DPmax) - 1) / Ms
        Lv = self.level(s)
        xbar, vc, wc, xc, yc = Lv["xbar"], Lv["vc"], Lv["wc"], Lv["xc"], Lv["yc"]
        Ptil = e * wK + lg * rho / 2
        m_emP = iv.exp(-iv.log(self.ep0)) * iv.sqrt(c) * iv.exp(Ptil)
        m_eP_c = self.ep0 / iv.sqrt(c) * iv.exp(Ptil)
        r2 = iv.sqrt(2)
        O1 = lg * Ximax / r2 + Ximax / c
        mbg = iv.sqrt(wc ** 2 + vc ** 2 + yc ** 2 + xc ** 2)
        O3 = (2 / c) * (Ximax / (2 * r2) + Ms * Psimax * Dmax / 2 + mbg * Ximax / r2)
        DQ = lg * m_emP * (Ms * EP * (Psimax / r2 + (xbar + Ms * Dmax / r2) * dPmax) + Ximax / r2
                           + Ms * (Dmax / r2) * dPmax + xbar * dPdiff)
        dDQ = (1 / c) * (Ms * EP * (Psimax / r2 + (yc + Ms * Dmax / r2) * dPmax) + Ximax / r2
                         + Ms * (Dmax / r2) * dPmax + yc * dPdiff)
        m_ePPth = m_eP_c * wc / c
        O2 = m_eP_c * DQ + r2 * (m_ePPth * DQ + dDQ)
        total = O1 + O2 + O3
        b_half = 1 / (2 * iv.mpf(Cs))          # Cs is an upper bound for C_s, so this is a lower bound for b/2
        return {"s": s, "r": str(r), "M_s": up(Ms), "Lambda1": up(L1), "Lambda2": up(L2), "Delta_max": up(Dmax),
                "Psi_max": up(Psimax), "Xi_max": up(Ximax), "O1": up(O1), "O2": up(O2), "O3": up(O3),
                "variation_upper": up(total), "variation_over_r_upper": up(total / ivq(r)),
                "b_half_lower": down(b_half), "below_b_half": bool(total.b < b_half.a)}


def tail_radius(bg, s=3):
    cosn, h = hs_norm_Y_parts(bg.K, s, bg.eps)
    Wn = bg.a * bg.eps * bg.K * (1 + iv.mpf(bg.K) ** 2) ** (iv.mpf(s) / 2) / iv.sqrt(2)
    Zup = iv.sqrt(Wn ** 2 + (bg.a * bg.eps * bg.K * bg.eph * (cosn + h)) ** 2)
    dl = delta_s(s, Fraction(1, 2))
    return {"Z_H3_upper": up(Zup), "delta": float(dl.a), "tail_radius_velocity_H3_lower": down((dl - Zup) / bg.a)}


def input_factor(bg):
    """I <= F ||Delta f||_{H^3} + |Delta lambda(a,0)|, F = a + (pi/sqrt3 + sqrt2) * 2 * (m_2(W(a))^2 + m_2(Y(a))^2)^{1/2}."""
    e, a, K = bg.eps, bg.a, bg.K
    mW = a * e * K * w(2, K)
    gB = w(2, K) * iv.exp(e * w(2, K))           # ||e^{eps cos K th} cos K th||_{B^2}
    mY = a * e * K * bg.eph * gB
    F = a + (iv.pi / iv.sqrt(3) + iv.sqrt(2)) * 2 * iv.sqrt(mW ** 2 + mY ** 2)
    return up(F)


def radius_search(bg, s, Cs):
    lo, hi = Fraction(0), None
    r = Fraction(1, 10 ** 6)
    best = None
    for _ in range(80):
        try:
            res = bg.nonlinear(s, Cs, r)
            ok = res["below_b_half"]
        except AssertionError:
            ok = False
        if ok:
            best = (r, res)
            lo = r
            r = r * 2 if hi is None else (lo + hi) / 2
        else:
            hi = r
            r = (lo + hi) / 2
        if hi is not None and lo > 0 and (hi - lo) / hi < Fraction(1, 1000):
            break
    return best


if __name__ == "__main__":
    t0 = time.time()
    out = {"platform": __import__("platform").platform(), "mpmath": mpmath.__version__,
           "M_s": {s: up(M_alg(s)) for s in (1, 2, 3)}}
    runs = []
    for eps in ("1/10000", "3/10000"):
        bg = Background(1, 2, Fraction(1, 5), Fraction(eps), "quarter")
        lin = bg.linear_constants(3)
        row = {"eps": eps, "delay": "pi/4", "linear": lin}
        for s in (1, 3):
            lev = [L for L in lin["levels"] if L["m"] == s and L["certified"]]
            if not lev:
                row[f"nonlinear_s{s}"] = {"certified": False}
                continue
            Cs = lev[0]["C_m_upper"]
            best = radius_search(bg, s, Cs)
            row[f"nonlinear_s{s}"] = ({"certified": True, "radius_H%d_lower" % s: float(best[0]), "detail": best[1],
                                       "b": 1 / Cs} if best else {"certified": False})
        row["tail"] = tail_radius(bg)
        row["input_factor_F"] = input_factor(bg)
        runs.append(row)
        print(json.dumps({"eps": eps, "C": [(L["m"], L.get("C_m_upper")) for L in lin["levels"]],
                          "r1": row.get("nonlinear_s1", {}).get("radius_H1_lower"),
                          "r3": row.get("nonlinear_s3", {}).get("radius_H3_lower")}), file=sys.stderr, flush=True)
    out["primary"] = runs
    delays = []
    for dl in ("3/10", "1/2", "7/10", "quarter", "9/10", "1"):
        bg = Background(1, 2, Fraction(1, 5), Fraction(1, 10000), dl)
        try:
            lin = bg.linear_constants(3)
            delays.append({"delay": "pi/4" if dl == "quarter" else dl,
                           "levels_reached": [L["m"] for L in lin["levels"] if L["certified"]],
                           "C_m_upper": [L.get("C_m_upper") for L in lin["levels"]],
                           "eps_times_C_m_upper": [L.get("eps_times_C_m_upper") for L in lin["levels"]],
                           "certified": [L["certified"] for L in lin["levels"]]})
        except AssertionError as exc:
            delays.append({"delay": dl, "error": str(exc)})
        print(json.dumps(delays[-1]), file=sys.stderr, flush=True)
    out["delay_dependence_eps_1e-4"] = delays
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
