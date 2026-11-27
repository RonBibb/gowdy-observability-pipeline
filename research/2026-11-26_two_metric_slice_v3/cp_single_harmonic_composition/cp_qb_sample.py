"""Route CP: own-code sample for the QB cross-check of B1's wave-C witness (lam = 3/100, eps = 1e-4, d = pi/2, config D).

Witness (b1_hs_localized/out/qb_summary.json, task2_bracket.best_input): f = (dP_t, e^P dQ_t)(a) = (eps phi, w),
w = sum_m b_m sin(m th) (exact b_m), phi = sum_k phi_k cos(k th) (any value in B1's enclosures; midpoints here).
Background at t = a = 2: P = 1/5 + eps cos th + eta cos 2th, Q = eps sin th + eta sin 2th, P_t = -1/4, Q_t = 0.

Part A (numerically observed): my own pseudo-spectral integrator of the Gowdy equations
    P_tt + P_t/t - P_thth = e^{2P}(Q_t^2 - Q_th^2),   Q_tt + Q_t/t - Q_thth = -2(P_t Q_t - P_th Q_th)
and of their linearization, one tangent column (the witness), DOP853, from t = a to c = a + pi/2 on an n-point grid.
Readings in RESULTS section 2's norms (||u||_{H^s}^2 = sum_k <k>^{2s} |u_k|^2, complex coefficients):
    V(c) = (dP, e^{P_bg(c)} dQ)(c) in H^{s+1},  dlambda_th = 2t(P_t P_th + e^{2P} Q_t Q_th) linearized, at c and at a,
each per unit eps ||w||_{H^s}, against B1's certified component bounds; the momentum defect is the mean of dlambda_th(a).
Part B (interval-certified, mpmath.iv): ||dlambda_th(a)||_{H^s} / (eps ||w||_{H^s}), with e^{u} (u = eps cos th +
eta cos 2th) as its Taylor polynomial of degree J plus a Wiener-norm tail sum_{j > J} U^j / j!, U = ||u||_{B^s},
weights w_s(j) = ((|j| + sqrt(j^2 + 4))/2)^s = sup_k (<k + j>/<k>)^s, so ||g v||_{H^s} <= ||g||_{B^s} ||v||_{H^s}.
Part C (exact arithmetic on B1's JSON): C_s(true) >= 1/(eps gain_s), the component sum, and the certified C_s above.

usage: python -B cp_qb_sample.py QB_SUMMARY LOC_JSON RADIUS_JSON N1 [N2 ...] > out/qb_crosscheck.json
"""
import hashlib
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np
from mpmath import iv
from scipy.integrate import solve_ivp

A = 2.0
EPS = 1e-4
LAM = 0.03
D = math.pi / 2
EPS_Q = Fraction(1, 10000)


def load_witness(summary):
    bi = summary["task2_bracket"]["best_input"]
    b = {int(m): Fraction(v) for m, v in bi["w_sine_coefficients_exact"].items()}
    phi = {int(k): (float(lo), float(hi)) for k, (lo, hi) in bi["phi_cos_coefficients_enclosure"].items()}
    return b, phi


class Gowdy:
    def __init__(self, n):
        self.n = n
        self.th = 2 * np.pi * np.arange(n) / n
        k = np.fft.rfftfreq(n, 1.0 / n)
        self.ik = 1j * k
        self.ik[-1] = 0.0
        self.mk2 = -k ** 2
        self.nfev = 0

    def d1(self, u):
        return np.fft.irfft(self.ik * np.fft.rfft(u), self.n)

    def d2(self, u):
        return np.fft.irfft(self.mk2 * np.fft.rfft(u), self.n)

    def rhs(self, t, y):
        self.nfev += 1
        P, Pt, Q, Qt, p, pt, q, qt = y.reshape(8, self.n)
        Pth, Qth, pth, qth = self.d1(P), self.d1(Q), self.d1(p), self.d1(q)
        E = np.exp(2 * P)
        Ptt = -Pt / t + self.d2(P) + E * (Qt * Qt - Qth * Qth)
        Qtt = -Qt / t + self.d2(Q) - 2 * (Pt * Qt - Pth * Qth)
        ptt = -pt / t + self.d2(p) + 2 * E * p * (Qt * Qt - Qth * Qth) + 2 * E * (Qt * qt - Qth * qth)
        qtt = -qt / t + self.d2(q) - 2 * (pt * Qt + Pt * qt - pth * Qth - Pth * qth)
        return np.concatenate([Pt, Ptt, Qt, Qtt, pt, ptt, qt, qtt])


def coeffs(u):
    n = len(u)
    return np.fft.fft(u) / n, np.fft.fftfreq(n, 1.0 / n)


def hs(u, s):
    c, k = coeffs(u)
    return float(np.sqrt(np.sum((1.0 + k ** 2) ** s * np.abs(c) ** 2)))


def float_run(n, b, phi):
    return float_run_eps(n, b, phi, EPS)


def float_run_eps(n, b, phi, EPS, modes=False):
    t0 = time.time()
    g = Gowdy(n)
    th = g.th
    eta = LAM * EPS
    P = 0.2 + EPS * np.cos(th) + eta * np.cos(2 * th)
    Q = EPS * np.sin(th) + eta * np.sin(2 * th)
    Pt = np.full(n, -0.25)
    Qt = np.zeros(n)
    fQ = sum(float(bm) * np.sin(m * th) for m, bm in b.items())
    fP = EPS * sum(0.5 * (lo + hi) * np.cos(k * th) for k, (lo, hi) in phi.items())
    y0 = np.concatenate([P, Pt, Q, Qt, np.zeros(n), fP, np.zeros(n), np.exp(-P) * fQ])
    atol = np.concatenate([np.full(4 * n, 1e-15), np.full(4 * n, 1e-18)])
    sol = solve_ivp(g.rhs, (A, A + D), y0, method="DOP853", rtol=1e-12, atol=atol, t_eval=[A + D])
    assert sol.success, sol.message
    c = A + D
    Pc, Ptc, Qc, Qtc, p, pt, q, qt = sol.y[:, -1].reshape(8, n)
    Pth_c, Qth_c, pth, qth = g.d1(Pc), g.d1(Qc), g.d1(p), g.d1(q)
    Ec = np.exp(2 * Pc)
    lam_c = 2 * c * (pt * Pth_c + Ptc * pth + 2 * p * Ec * Qtc * Qth_c + Ec * (qt * Qth_c + Qtc * qth))
    Pth_a, Qth_a = g.d1(P), g.d1(Q)
    lam_a = 2 * A * (fP * Pth_a + np.exp(P) * Qth_a * fQ)
    zc = np.exp(Pc) * q
    defect = float(abs(coeffs(lam_a)[0][0]))
    levels = []
    for s in range(4):
        nw = hs(fQ, s)
        nf = math.hypot(hs(fP, s), nw)
        V = math.hypot(hs(p, s + 1), hs(zc, s + 1))
        Lc, La = hs(lam_c, s), hs(lam_a, s)
        levels.append(dict(s=s, V_over_eps_w=V / (EPS * nw), lambda_c_over_eps_w=Lc / (EPS * nw),
                           lambda_a_over_eps_w=La / (EPS * nw), gain_over_eps=(V + Lc + La) / (EPS * nf),
                           f_over_w=nf / nw))
    cmax = coeffs(lam_c)[0]
    kk = coeffs(lam_c)[1]
    top = float(np.max(np.abs(cmax[np.abs(kk) >= n // 2 - 8])))
    rec = dict(n=n, eps=EPS, nfev=g.nfev, wall_s=time.time() - t0, momentum_defect_abs=defect,
               momentum_defect_over_fL2=defect / math.hypot(hs(fP, 0), hs(fQ, 0)),
               lambda_c_top8_modes_abs=top, levels=levels)
    if modes:
        cp, kp = coeffs(p)
        cq, _ = coeffs(q)
        rec["P_cos_over_eps"] = {int(k): float(2 * cp[i].real / EPS) for i, k in enumerate(kp) if 25 <= k <= 103}
        rec["Q_sin_over_eps"] = {int(k): float(-2 * cq[i].imag / EPS) for i, k in enumerate(kp) if 25 <= k <= 103}
    return rec


def mode_compare(run, summary, floor=1e-9):
    bi = summary["task2_bracket"]["best_input"]
    out = {}
    for name, key in (("P", "first_order_terminal_P_cos_coefficients_over_eps"),
                      ("Q", "first_order_terminal_Q_sin_coefficients_over_eps")):
        enc = {int(k): v for k, v in bi[key].items()}
        fl = run[name + ("_cos_over_eps" if name == "P" else "_sin_over_eps")]
        rows, inside, tested, worst = [], 0, 0, 0.0
        for k, (lo, hi) in sorted(enc.items()):
            if max(abs(lo), abs(hi)) < floor or k not in fl:
                continue
            x = fl[k]
            tested += 1
            ok = lo <= x <= hi
            inside += ok
            exc = 0.0 if ok else (lo - x if x < lo else x - hi) / max(abs(lo), abs(hi))
            worst = max(worst, exc)
            rows.append(dict(k=k, lo=lo, hi=hi, float=x, inside=ok))
        out[name] = dict(tested=tested, inside=inside, worst_relative_excess=worst, rows=rows)
    return out


def ivf(fr):
    return iv.mpf(fr.numerator) / fr.denominator


def conv(f, g):
    h = {}
    for j, x in f.items():
        for l, y in g.items():
            h[j + l] = h.get(j + l, iv.mpf(0)) + x * y
    return h


def lambda_a_interval(b, phi, J=6):
    iv.prec = 113
    eps, lam = ivf(EPS_Q), ivf(Fraction(3, 100))
    eta = lam * eps
    u = {1: eps / 2, -1: eps / 2, 2: eta / 2, -2: eta / 2}
    E, term = {0: iv.mpf(1)}, {0: iv.mpf(1)}
    for j in range(1, J + 1):
        term = {k: v / j for k, v in conv(term, u).items()}
        for k, v in term.items():
            E[k] = E.get(k, iv.mpf(0)) + v
    G = conv(E, {1: iv.mpf(1) / 2, -1: iv.mpf(1) / 2, 2: lam, -2: lam})
    wr = {}
    for m, bm in b.items():
        wr[m], wr[-m] = ivf(bm) / 2, -ivf(bm) / 2
    ph = {}
    for k, (lo, hi) in phi.items():
        x = iv.mpf([lo, hi])
        ph[k], ph[-k] = x / 2, x / 2
    main = conv(G, wr)
    phip = conv(ph, {1: iv.mpf(1) / 2, -1: -iv.mpf(1) / 2, 2: lam, -2: -lam})
    e5 = iv.exp(iv.mpf(1) / 5)
    out = []
    for s in range(4):
        wt = lambda j: ((abs(j) + iv.sqrt(iv.mpf(j) ** 2 + 4)) / 2) ** s
        ks = set(main) | set(phip)
        tot = {k: 2 * A * (e5 * main.get(k, iv.mpf(0)) - eps * phip.get(k, iv.mpf(0))) for k in ks}
        wonly = {k: 2 * A * e5 * main.get(k, iv.mpf(0)) for k in main}
        S = lambda dct: sum(((1 + iv.mpf(k) ** 2) ** s * dct[k] ** 2 for k in dct), iv.mpf(0))
        nw = iv.sqrt(sum(((1 + iv.mpf(m) ** 2) ** s * ivf(bm) ** 2 / 2 for m, bm in b.items()), iv.mpf(0)))
        U = eps * wt(1) + eta * wt(2)
        tailE = U ** (J + 1) / math.factorial(J + 1) * iv.exp(U)
        tail = 2 * A * e5 * tailE * (wt(1) + 2 * lam * wt(2)) * nw
        St, Sw = S(tot), S(wonly)
        up_ = (iv.sqrt(iv.mpf(St.b)) + tail) / nw
        lo_ = (iv.sqrt(iv.mpf(max(St.a, 0))) - tail) / nw
        phi_only = iv.sqrt(S({k: 2 * A * eps * v for k, v in phip.items()})) / nw
        out.append(dict(s=s, ratio_lower=float(lo_.a), ratio_upper=float(up_.b),
                        w_part_upper=float(((iv.sqrt(iv.mpf(Sw.b)) + tail) / nw).b), phi_part_upper=float(phi_only.b),
                        taylor_tail_upper=float((tail / nw).b)))
    return out


def bracket(summary, loc, radius):
    best = summary["task2_bracket"]["best_C_s_true_lower"]
    Cup = radius["C_used"]
    rows = []
    for lvl in loc["levels"]:
        s = lvl["s"]
        L = lvl["localized"]
        g = Fraction(L["gain_over_eps_upper"])
        Crec = 1 / (g * EPS_Q)
        parts = dict(V1=lvl["V_first_order_over_eps"][1], dE_R2=math.pi / 2 * L["R2_over_eps_upper"],
                     L1=lvl["dlambda_c_first_order_over_eps"][1], rem_c=sum(L["remainders_dlambda_c_over_eps"]),
                     Ra=lvl["dlambda_a_over_eps_upper"])
        gsum = sum(parts.values())
        rows.append(dict(s=s, gain_over_eps_upper=float(g), C_true_lower_recomputed=float(Crec),
                         C_true_lower_B1=L["C_s_true_lower"], summary_best=best[str(s)]["value"],
                         rel_diff=float(abs(Crec - Fraction(L["C_s_true_lower"])) / Crec),
                         components=parts, component_sum=gsum, component_sum_minus_gain=gsum - float(g),
                         C_certified_upper=Cup[s], below_certified=bool(float(Crec) < Cup[s]),
                         bracket_ratio=Cup[s] / float(Crec)))
    return rows


def main(a):
    summary = json.load(open(a[1]))
    loc = json.load(open(a[2]))
    radius = json.load(open(a[3]))
    b, phi = load_witness(summary)
    rec = dict(inputs={p: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in a[1:4]},
               witness=dict(w_modes=sorted(b), phi_modes=sorted(phi),
                            parity=dict(w_sine_on_even_modes=all(m % 2 == 0 for m in b),
                                        phi_cosine_on_odd_modes=all(k % 2 == 1 for k in phi))))
    rec["part_B_lambda_a_interval"] = lambda_a_interval(b, phi)
    rec["part_C_bracket"] = bracket(summary, loc, radius)
    rec["part_A_float"] = [float_run(int(n), b, phi) for n in a[4:]]
    bounds = []
    for lvl in loc["levels"]:
        L = lvl["localized"]
        bounds.append(dict(s=lvl["s"],
                           V=lvl["V_first_order_over_eps"][1] + math.pi / 2 * L["R2_over_eps_upper"],
                           V_first_order=lvl["V_first_order_over_eps"],
                           lambda_c=lvl["dlambda_c_first_order_over_eps"][1] + sum(L["remainders_dlambda_c_over_eps"]),
                           lambda_c_first_order=lvl["dlambda_c_first_order_over_eps"],
                           lambda_a=lvl["dlambda_a_over_eps_upper"], gain=L["gain_over_eps_upper"]))
    rec["B1_component_bounds_per_eps_w"] = bounds
    fl = rec["part_A_float"][-1]["levels"]
    rec["falsifier_component_above_bound"] = any(
        fl[i]["V_over_eps_w"] > bounds[i]["V"] or fl[i]["lambda_c_over_eps_w"] > bounds[i]["lambda_c"]
        or fl[i]["lambda_a_over_eps_w"] > bounds[i]["lambda_a"] for i in range(4))
    rec["lambda_a_interval_above_B1"] = any(
        rec["part_B_lambda_a_interval"][i]["ratio_upper"] > bounds[i]["lambda_a"] for i in range(4))
    print(json.dumps(rec, indent=1))


def eps_scan(a):
    summary = json.load(open(a[2]))
    b, phi = load_witness(summary)
    n = int(a[3])
    runs = []
    for e in a[4:]:
        r = float_run_eps(n, b, phi, float(e), modes=True)
        r["first_order_mode_check"] = mode_compare(r, summary)
        for nm in ("P_cos_over_eps", "Q_sin_over_eps"):
            r.pop(nm)
        runs.append(r)
    loc = summary["task2_bracket"]["best_input"]["per_level"]
    first = [dict(s=L["s"], V_first_order=L["V_first_order_over_eps"],
                  lambda_c_first_order=L["dlambda_c_first_order_over_eps"]) for L in loc]
    print(json.dumps(dict(inputs={a[2]: hashlib.sha256(open(a[2], "rb").read()).hexdigest()},
                          B1_first_order_enclosures=first, runs=runs), indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "eps-scan":
        eps_scan(sys.argv)
    else:
        main(sys.argv)
