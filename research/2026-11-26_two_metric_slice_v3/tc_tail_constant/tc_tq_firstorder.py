#!/usr/bin/env python3
"""Route TQ (wave D): independent check of B1's first-order readings (and their quadrature remainders) and of its
reading remainders, at the frozen point lam = 3/100, eps = 1e-4, d = pi/2, for B1's packet (w + eps phi).

TC's own derivation (frame formulation, Z = sqrt(t/c) V, V = (dP, e^P dQ)):
- Z_{h,w}: flat Q-wave, z_Q = sqrt(a/c) sum b_m sin(m(t-a))/m sin(m th); Z_{h,w}(c) = 0 at d = pi/2.
- first-order source: S_P = 2 omega1_t d_t z_Q - 2 omega1_th d_th z_Q, omega1 = e^{P_h} Q1, Q1 = eps cos(t-a) sin th +
  eta cos(2(t-a)) sin 2th; per unit eps, output cos(k th):
    k = m-1: -sqrt(a/c) e^{P_h} b_m sin((m+1)x);  k = m+1: ... sin((m-1)x);  k = m-+2: -2 lam sqrt(a/c) e^{P_h} b_m sin((m+-2)x)
  (x = t - a, e^{P_h(t)} = e^{1/5} sqrt(a/t)); S_Q = (V-1/2)_1 z_Q / t^2.
- P-reading A_k = int G_P(c, t) S_P,k dt, G_P = sin(k(c-t))/k + O(0.055089/k^2) (route TB); the flat integral is exact:
  sqrt(a/(a+x)) expanded about x0 = d/2 (binomial series, rigorous tail), polynomial x cosine integrated by recursion.
- phi cancellation (odd k): + phi_k sqrt(a/c)(sin(kd)/k + e_k), |e_k| <= 0.055089/k^2.
- lc_k (k = m +- 2): 2 c lam e^{P_h(c)} sqrt(a/c) b_m cos(m d) (from -2c <d_t Z_{h,w}(c), U_th,1(c)>).
- Q-reading: |B_k| <= (1/k) sqrt(a/c) ln(c/a) [sum_{|m-k|=1} |b_m|/(2m) + sum_{|m-k|=2} lam |b_m|/m]  (|p1'| <= 1, |p2'| <= 2).
- readings: V1 = ||(A, B)||_{H^{s+1}}/||w||_{H^s}, L1 = ||-k A_k + lc_k||_{H^s}/||w||_{H^s}.
- reading remainder term not in B1's three Bn calls: -2c <U_t,h, omega_th J Y1>, |.|_{H^s} <= N_s(omega_th(c)) d E(Y1),
  N_s(omega_th(c)) <= e^{P_h(c)} eps 2 lam (1 + 2/kmin)^s + rho_loc/c (cos d = 0 at the half turn).
Usage: python -B tc_tq_firstorder.py B1_LOC_JSON out/tq_firstorder.json
"""
import json
import math
import platform
import sys
from fractions import Fraction as Fr

import mpmath
from mpmath import iv, mp

iv.dps = 40
mp.dps = 30


def q(x):
    x = Fr(x)
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)


def up(x):
    v = float(x.b)
    return v if mpmath.mpf(v) >= x.b else math.nextafter(v, math.inf)


def dn(x):
    v = float(x.a)
    return v if mpmath.mpf(v) <= x.a else math.nextafter(v, -math.inf)


def hull(x, y):
    return iv.mpf([min(x.a, y.a), max(x.b, y.b)])


def sin_half_pi(k):          # sin(k pi/2), exact
    k %= 4
    return [0, 1, 0, -1][k]


def cos_half_pi(k):
    k %= 4
    return [1, 0, -1, 0][k]


def cos_moments(om, psi, h, J):
    """C_j = int_{-h}^{h} u^j cos(om u + psi) du, j = 0..J (om != 0), interval recursion."""
    sp, sm = iv.sin(om * h + psi), iv.sin(-om * h + psi)
    cp, cm = iv.cos(om * h + psi), iv.cos(-om * h + psi)
    C = [(sp - sm) / om]
    S = [-(cp - cm) / om]
    for j in range(1, J + 1):
        bc = (h ** j * sp - (-h) ** j * sm) / om
        bs = -(h ** j * cp - (-h) ** j * cm) / om
        Cj = bc - j * S[j - 1] / om
        Sj = bs + j * C[j - 1] / om
        C.append(Cj)
        S.append(Sj)
    return C


def main(b1json, outp):
    B1 = json.load(open(b1json))
    inp = B1["input"]
    b = {int(m): q(Fr(v)) for m, v in inp["coefficients"].items()}
    phi = {int(k): iv.mpf([v[0], v[1]]) for k, v in inp["phi_cos_coefficients"].items()}
    ms = sorted(b)
    a = q(2)
    d = iv.pi / 2
    c = a + d
    lam = q(Fr(3, 100))
    eps = q(Fr(1, 10000))
    E5 = iv.exp(q(Fr(1, 5)))
    sac = iv.sqrt(a / c)
    ePc = E5 * sac                       # e^{P_h(c)}
    kmin = 30
    bes = q(Fr(55089, 1000000))          # Bessel-flat constant for k >= 30 (TB: 0.0550885 rounded up)
    # binomial expansion of sqrt(a/(a+x)) about x0 = d/2
    x0 = d / 2
    A0 = a + x0
    h = d / 2
    rho = h / A0
    J = 34
    g = []
    for j in range(J + 1):
        cb = Fr(1)
        for i in range(j):
            cb *= Fr(-1, 2) - i
        cb /= math.factorial(j)
        g.append(iv.sqrt(a / A0) * q(cb) / A0 ** j)
    epsR = iv.sqrt(a / A0) * rho ** (J + 1) / (1 - rho)

    def I_kn(k, n):
        # int_0^d sqrt(a/(a+x)) sin(k(d-x)) sin(n x) dx
        om1, psi1 = -(k + n), k * d - (k + n) * x0
        om2, psi2 = (n - k), k * d + (n - k) * x0
        C1 = cos_moments(iv.mpf(om1), psi1, h, J)
        C2 = cos_moments(iv.mpf(om2), psi2, h, J)
        val = sum((g[j] * (C1[j] - C2[j]) for j in range(J + 1)), iv.mpf(0)) / 2
        return val + iv.mpf([-1, 1]) * (epsR * d).b

    intg = 2 * iv.sqrt(a) * (iv.sqrt(c) - iv.sqrt(a))   # int_0^d sqrt(a/(a+x)) dx
    pairs = {}
    for m in ms:
        for sh, n, coef in ((-1, m + 1, iv.mpf(1)), (1, m - 1, iv.mpf(1)), (-2, m + 2, 2 * lam), (2, m - 2, 2 * lam)):
            k = m + sh
            pairs.setdefault(k, []).append((m, n, coef))
    ks = sorted(pairs)
    A, Bz, lc, Aflat = {}, {}, {}, {}
    for k in ks:
        val = iv.mpf(0)
        absum = iv.mpf(0)
        for (m, n, coef) in pairs[k]:
            val += b[m] * (-coef) * sac * E5 * I_kn(k, n) / k
            absum += abs(b[m]) * coef
        Aflat[k] = val
        corr = bes / iv.mpf(k) ** 2 * sac * E5 * intg * absum
        Ak = val + iv.mpf([-1, 1]) * corr.b
        if k % 2 == 1 and k in phi:
            ek = iv.mpf([-1, 1]) * (bes / iv.mpf(k) ** 2).b
            yk = sac * (iv.mpf(sin_half_pi(k)) / k + ek)
            Ak = Ak + phi[k] * yk
        A[k] = Ak
        # Q-reading crude bound (frame)
        bq = iv.mpf(0)
        for m in (k - 1, k + 1):
            if m in b:
                bq += abs(b[m]) / (2 * m)
        for m in (k - 2, k + 2):
            if m in b:
                bq += lam * abs(b[m]) / m
        Bz[k] = sac * iv.log(c / a) * bq / k
        # lc term at k = m +- 2
        lv = iv.mpf(0)
        for m in (k - 2, k + 2):
            if m in b:
                lv += 2 * c * lam * ePc * sac * b[m] * cos_half_pi(m)
        lc[k] = lv
    # compare with B1's saved A_k, lc
    A_B1 = {int(k): iv.mpf(v) for k, v in inp["A_P_coefficients_over_eps"].items()}
    lc_B1 = {int(k): iv.mpf(v) for k, v in inp["lc_extra_over_eps"].items()}
    overlap = all((A[k].a <= A_B1[k].b and A_B1[k].a <= A[k].b) for k in ks)
    lc_overlap = all((lc[k].a <= lc_B1[k].b and lc_B1[k].a <= lc[k].b) for k in ks)
    maxwidth_mine = max(float(A[k].delta) for k in ks)
    maxwidth_B1 = max(float(A_B1[k].delta) for k in ks)
    # float control: direct quadrature of one flat integral
    km, nm = 63, 65
    fl = mp.quad(lambda x: mp.sqrt(2 / (2 + x)) * mp.sin(km * (mp.pi / 2 - x)) * mp.sin(nm * x), [0, mp.pi / 4, mp.pi / 2])
    mine_I = I_kn(km, nm)
    levels = []
    lev = {L["s"]: L for L in B1["levels"]}
    for s in range(4):
        wsq = lambda k: (1 + iv.mpf(k) ** 2) ** s
        nw = iv.sqrt(sum((b[m] ** 2 * wsq(m) / 2 for m in ms), iv.mpf(0)))
        V2 = sum((A[k] ** 2 * (1 + iv.mpf(k) ** 2) ** (s + 1) / 2 for k in ks), iv.mpf(0)) + \
            sum((Bz[k] ** 2 * (1 + iv.mpf(k) ** 2) ** (s + 1) / 2 for k in ks), iv.mpf(0))
        Vp2 = sum((A[k] ** 2 * (1 + iv.mpf(k) ** 2) ** (s + 1) / 2 for k in ks), iv.mpf(0))
        L2 = sum(((-k * A[k] + lc[k]) ** 2 * wsq(k) / 2 for k in ks), iv.mpf(0))
        V1 = iv.sqrt(V2) / nw
        V1P = iv.sqrt(Vp2) / nw
        L1 = iv.sqrt(L2) / nw
        Ls = lev[s]
        loc = Ls["localized"]
        rho_loc = iv.mpf(Ls["constants"]["rho_loc"])
        EZ1 = iv.mpf(loc["EW_over_eps"]) * eps + iv.mpf(loc["R2_over_eps_upper"]) * eps
        Nom_c = ePc * eps * 2 * lam * (1 + iv.mpf(2) / kmin) ** s + rho_loc / c
        r6 = Nom_c * d * EZ1                                   # per unit ||w||_{H^s}, B1's ||Y|| <= d E
        r6s = Nom_c * EZ1 / kmin                               # Y1 lives on |k| >= kmin: ||Y1||_{H^s} <= E(Y1)/kmin
        rems = sum((iv.mpf(x) for x in loc["remainders_dlambda_c_over_eps"]), iv.mpf(0))
        R2 = iv.mpf(loc["R2_over_eps_upper"])
        Ra = iv.mpf(Ls["dlambda_a_over_eps_upper"])
        gain_B1 = iv.mpf(loc["gain_over_eps_upper"])
        gain_mine = hi_ = V1 + L1 + d * R2 + rems + r6 / eps + Ra
        gain_B1_plus_r6 = gain_B1 + r6 / eps
        gain_B1_plus_r6s = gain_B1 + r6s / eps
        gain_mine_s = V1 + L1 + d * R2 + rems + r6s / eps + Ra
        levels.append(dict(
            s=s, V1_mine_upper=up(V1), V1_P_part_mine=[dn(V1P), up(V1P)], V1_B1=Ls["V_first_order_over_eps"],
            L1_mine=[dn(L1), up(L1)], L1_B1=Ls["dlambda_c_first_order_over_eps"],
            r6_missing_term_over_eps_upper=up(r6 / eps),
            gain_B1=float(loc["gain_over_eps_upper"]), gain_B1_plus_r6_upper=up(gain_B1_plus_r6),
            gain_with_TC_first_order_and_r6_upper=up(gain_mine),
            C_s_true_lower_B1_plus_r6=float(dn(1 / (gain_B1_plus_r6 * eps))),
            C_s_true_lower_TC=float(dn(1 / (gain_mine * eps))),
            r6_sharp_over_eps_upper=up(r6s / eps), gain_B1_plus_r6_sharp_upper=up(gain_B1_plus_r6s),
            C_s_true_lower_B1_plus_r6_sharp=float(dn(1 / (gain_B1_plus_r6s * eps))),
            gain_TC_first_order_r6_sharp_upper=up(gain_mine_s),
            C_s_true_lower_TC_r6_sharp=float(dn(1 / (gain_mine_s * eps)))))
    out = dict(
        A_overlap_all=bool(overlap), lc_overlap_all=bool(lc_overlap), n_modes=len(ks),
        A_maxwidth_mine=maxwidth_mine, A_maxwidth_B1=maxwidth_B1,
        A_mine={str(k): [dn(A[k]), up(A[k])] for k in ks}, lc_mine={str(k): [dn(lc[k]), up(lc[k])] for k in ks},
        Bq_crude_upper={str(k): up(Bz[k]) for k in ks},
        expansion=dict(J=J, rho=up(rho), tail=up(epsR)),
        control_flat_integral=dict(k=km, n=nm, mpquad=float(fl), mine=[dn(mine_I), up(mine_I)]),
        levels=levels,
        meta=dict(platform=platform.platform(), mpmath=mpmath.__version__, argv=sys.argv))
    txt = json.dumps(out, indent=1)
    open(outp, "w").write(txt + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("A_mine", "lc_mine", "Bq_crude_upper")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
