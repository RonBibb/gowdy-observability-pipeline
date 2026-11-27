"""Route CP: cross-check of route QB (B1) at lam = 3/100, eps = 1e-4, d = pi/2 (wave C, 23:45Z-00:25Z).

Independent re-implementations, from DERIVATION_B1.md's formulas (no B1 code imported):
  A. Lemma H (high band): kQ_i = kappa - G sum_{j>=1} C(i,j) N^(j) K0^-j - G d2 sum_j C(i,j) K^(j) Eh_{i-j}
     - sum_j C(i,j) N_a^(j) Eh_{i-j}, Eh_m = G (nu_m K0^{m-i} + d2 sum_j C(m,j) K^(j) Eh_{m-j}),
     nu_m = sum_r C(m,r) N^(r) K0^-r, from H2C's certified jets (h2c_composition/out/halfturn_e1e-4.json);
     e_Q = max_i (kappa - kQ_i). Compared with B1's highband JSON.
  B. Lemma S: khat_s >= min over theta in [0, pi/2] of kappa sqrt(sD^2 cos^2 + ((sin - ell cos)_+)^2) - e_Q sin,
     enclosed by interval subdivision of theta (outward rounded), from QB's sigma_D, ell.
  C. The gamma chain C_s <= sqrt(c/a) G_s (g_s + Leib_s + E_s), g_s = P_s/khat_s, P_s = max(1, M_s(nu_a)) G_s E_s
     + sqrt(a/c) F_s, Leib_s = (sum_i C(s,i)(sum_{j>=1} C(i,j) N^(j) g_{i-j})^2)^{1/2}, per reading type, from B1's
     constants JSON and the khat of B.
  D. r_3 from C_3 with H2C's radius code (route 1's var(r)), at the point d = pi/2 and on the cell.

usage: python -B cp_qb_check.py [s:sigma_D:ell ...] > out/qb_crosscheck.json
"""
import json
import math
import os
import sys
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
B1 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/b1_hs_localized"
sys.path.insert(0, H2C)
import h2c_lib as LB  # noqa: E402
from h2c_lib import iv, ivq, up, down  # noqa: E402
from h2c_radius import radius_search  # noqa: E402
from h2_homog import Mode  # noqa: E402


def U_(x):
    return iv.mpf(math.nextafter(float(x), math.inf))


def L_(x):
    return iv.mpf(math.nextafter(float(x), -math.inf))


def lemma_H(J, K0, smax=3):
    kap = L_(J["kappa_lower"])
    G = U_(J["G0_upper"])
    N = [iv.mpf(1)] + [U_(x) for x in J["terminal"]["N_nu_c_upper"]]
    Na = [iv.mpf(1)] + [U_(x) for x in J["initial"]["N_nu_a_upper"]]
    K = [iv.mpf(0)] + [U_(x) for x in J["K"][1:]]
    d2 = ivq(Fraction(7859, 5000))
    K0 = iv.mpf(K0)
    out = []
    for s in range(smax + 1):
        kQ = []
        for i in range(s + 1):
            nu = [sum((math.comb(m, r) * N[r] / K0 ** r for r in range(m + 1)), iv.mpf(0)) for m in range(i + 1)]
            Eh = []
            for m in range(i + 1):
                Eh.append(G * (nu[m] * K0 ** (m - i) + d2 * sum((math.comb(m, j) * K[j] * Eh[m - j]
                                                                 for j in range(1, m + 1)), iv.mpf(0))))
            val = kap - G * sum((math.comb(i, j) * N[j] / K0 ** j for j in range(1, i + 1)), iv.mpf(0)) \
                - G * d2 * sum((math.comb(i, j) * K[j] * Eh[i - j] for j in range(1, i + 1)), iv.mpf(0)) \
                - sum((math.comb(i, j) * Na[j] * Eh[i - j] for j in range(1, i + 1)), iv.mpf(0))
            kQ.append(float(down(val)))
        out.append(dict(s=s, kQ_i_lower=kQ, e_Q_upper=float(up(max(kap - iv.mpf(x) for x in kQ)))))
    return out


def lemma_S(kap, sD, ell, eQ, n=4096):
    """Certified lower bound of min_theta f(theta) by interval subdivision of [0, pi/2]."""
    best = None
    kap, sD, ell, eQ = L_(kap), L_(sD), U_(ell), U_(eQ)
    for k in range(n):
        th = iv.mpf([(iv.pi / 2 * k / n).a, (iv.pi / 2 * (k + 1) / n).b])
        c, s = iv.cos(th), iv.sin(th)
        w = s - ell * c
        wp = iv.mpf([max(w.a, 0), max(w.b, 0)])
        val = kap * iv.sqrt(sD ** 2 * c ** 2 + wp ** 2) - eQ * s
        best = val.a if best is None else min(best, val.a)
    return float(best)


def gamma_chain(rows, kh, N, c1, c2):
    sc, sa = iv.sqrt(c2 / 2), iv.sqrt(2 / c1)
    g, Cs = [], []
    for s in range(len(kh)):
        r = rows[s]
        Gs = U_(r["G_s_upper"])
        Mx = iv.mpf(max(1.0, r["M_nu_a_upper"]))
        E = [U_(x) for x in r["E_s_coef_upper"]]
        F = [U_(x) for x in r["F_s_coef_upper"]]
        P = [Mx * Gs * E[t] + sa * F[t] for t in range(3)]
        gs = [P[t] / kh[s] for t in range(3)]
        g.append(gs)
        per = []
        for t in range(3):
            tot = iv.mpf(0)
            for i in range(s + 1):
                inner = sum((math.comb(i, j) * N[j] * g[i - j][t] for j in range(1, i + 1)), iv.mpf(0))
                tot += math.comb(s, i) * inner ** 2
            per.append(sc * Gs * (gs[t] + iv.sqrt(tot) + E[t]))
        Cs.append(float(max(x.b for x in per)))
    return Cs


def radius(C3, point=True):
    D1, D2 = (iv.pi / 2, iv.pi / 2) if point else (Fraction(7849, 5000), Fraction(7859, 5000))
    bg = LB.Bg(Fraction(1, 10000), Fraction(3, 100), D1, D2, smax=3, mode_cls=Mode)
    best = radius_search(bg, 3, C3)
    return dict(r3_exact=str(best[0]), r3_float=float(best[0]), L3=best[1]["variation_over_r_upper"])


def main():
    J = json.load(open(os.path.join(H2C, "out", "halfturn_e1e-4.json")))
    HB = json.load(open(os.path.join(B1, "out", "highband_e1e-4.json")))
    mine = lemma_H(J, 256)
    theirs = [r for r in HB["rows"] if r["K0"] == 256][0]["levels"]
    cmpH = [dict(s=m["s"], mine=m["kQ_i_lower"], b1=t["kQ_i_lower"],
                 max_abs_diff=max(abs(a - b) for a, b in zip(m["kQ_i_lower"], t["kQ_i_lower"]))) for m, t in zip(mine, theirs)]
    out = dict(lemma_H_K0_256=mine, lemma_H_vs_B1=cmpH)
    qb = [a for a in sys.argv[1:] if a.count(":") == 2]
    if qb:
        N = [iv.mpf(1)] + [U_(x) for x in J["terminal"]["N_nu_c_upper"]]
        kap = J["kappa_lower"]
        kh = [L_(kap)]
        lem = {}
        for a in qb:
            s, sD, ell = a.split(":")
            s = int(s)
            eQ = mine[s]["e_Q_upper"]
            lem[s] = dict(sigma_D=float(sD), ell=float(ell), e_Q=eQ, khat_lower=lemma_S(kap, float(sD), float(ell), eQ))
        for s in (1, 2, 3):
            kh.append(L_(lem[s]["khat_lower"]))
        CONS = json.load(open(os.path.join(B1, "out", "constants_v2_e1e-4.json")))
        c1, c2 = ivq(2) + ivq(Fraction(7849, 5000)), ivq(2) + ivq(Fraction(7859, 5000))
        Cs = gamma_chain(CONS["rows"], kh, N, c1, c2)
        out.update(lemma_S=lem, C_s_gamma_chain_upper=Cs, radius_point=radius(Cs[3], True),
                   radius_cell=radius(Cs[3], False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
