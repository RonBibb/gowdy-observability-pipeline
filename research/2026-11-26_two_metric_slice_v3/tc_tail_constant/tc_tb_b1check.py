#!/usr/bin/env python3
"""Route TB (wave D): independent referee check of B1's packet-gain certificate (b1_qb_packet_loc.py): the O(eps^2)
source constants a_t, a_th, m_Mr, K_s, c2_s (localized, kmin = 30, and full B^s) and the Bessel-flat comparison.

Independent pieces (TC's own derivation; see NOTES.md wave D, TB entries):
- background first-order modes on [a, c]: P-sector Bessel modes p_k (p_k(a) = 1, p_k'(a) = 0) obey the energy identity
  d/dt (p'^2 + k^2 p^2) = -2 p'^2/t <= 0, so |p_k| <= 1 and |p_k'| <= k; Q-sector flat modes cos(k(t - a));
  t e^{P_h(t)} = e^{1/5} sqrt(a t) <= e^{1/5} sqrt(a c), e^{P_h(t)} <= e^{1/5};
- M0 t^2 = diag(1/4, 0) + E with E = [[-2X^2 + 2Y^2, 2(V-1/2)X - 2WY], [X, -(V-1/2) - (V-1/2)^2 + W^2 - X^2 + Y^2]];
  first-order part [[0, 0], [X1, -(V-1/2)_1]], the rest second order;
- localized multiplier: for u supported on |k| >= kmin, ||g u||_{H^s} <= sum_j |g_j| (1 + |j|/kmin)^s ||u||_{H^s};
- Bessel-flat: z'' + (k^2 + 1/(4t^2)) z = 0, z(tau) = 0, z'(tau) = 1 gives |z(c) - sin(k(c - tau))/k| <= Q e^{Q/k}/k^2,
  Q = (1/tau - 1/c)/4 <= (1/a - 1/c)/4 (Duhamel + Gronwall).
Inputs taken as given: H2C's background remainders rho_m (B^m, summed over the four Riemann variables), copied from B1's
JSON; B1's saved constants for comparison.
Usage: python -B tc_tb_b1check.py B1_LOC_JSON out/tb_b1check.json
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


def wB(m, j):
    j = iv.mpf(abs(j))
    return ((j + iv.sqrt(j ** 2 + 4)) / 2) ** m


def main(b1json, outp):
    B1 = json.load(open(b1json))
    lev = {L["s"]: L for L in B1["levels"]}
    eps, lam, a = q(Fr(1, 10000)), q(Fr(3, 100)), q(2)
    d = iv.pi / 2
    c = a + d
    d2 = q(Fr(7859, 5000))
    E5 = iv.exp(q(Fr(1, 5)))
    kmin = 30
    ms = [int(m) for m in B1["input"]["modes"]]
    rows = {}
    for s in range(4):
        L = lev[s]
        rho_m = [iv.mpf(x) for x in L["constants"]["rho_m"]]
        rho_full = rho_m[s]
        rho_loc = sum((math.comb(s, m) * rho_m[m] / iv.mpf(kmin) ** m for m in range(s + 1)), iv.mpf(0))
        # mode-shift weights on the packet modes (support of Z_{h,w} and its derivatives)
        r1 = max(((1 + iv.mpf(m + 1) ** 2) / (1 + iv.mpf(m) ** 2)) ** (iv.mpf(s) / 2) for m in ms)
        r2 = max(((1 + iv.mpf(m + 2) ** 2) / (1 + iv.mpf(m) ** 2)) ** (iv.mpf(s) / 2) for m in ms)
        S_loc = (1 + iv.mpf(1) / kmin) ** s + 2 * lam * (1 + iv.mpf(2) / kmin) ** s
        S_full = wB(s, 1) + 2 * lam * wB(s, 2)
        out = {}
        for tag, S, rho in (("loc", S_loc, rho_loc), ("full", S_full, rho_full)):
            # first-order amplitudes on [a, c]: V - 1/2: eps t|p1'|, eta t|p2'| <= eps c, 2 lam eps c;
            # W: eps t|p1|, 2 eta t|p2| <= eps c, 2 lam eps c;  X, Y: t e^{P_h} (eps, 2 eta) <= e^{1/5} sqrt(ac) (eps, 2 lam eps)
            vb = eps * c * S + rho / 2
            xb = eps * E5 * iv.sqrt(a) * iv.sqrt(c) * S + rho / 2
            m_om = eps * E5 * S + rho / (2 * a)                 # omega_t = -X/t, omega_th = Y/t, e^{P_h} <= e^{1/5}
            # E entries (sup-type multiplier bounds), Frobenius
            e11 = 2 * xb ** 2 + 2 * xb ** 2
            e12 = 2 * vb * xb + 2 * vb * xb
            e21 = xb
            e22 = vb + vb ** 2 + vb ** 2 + xb ** 2 + xb ** 2
            m_Mr = iv.sqrt(e11 ** 2 + e12 ** 2 + e21 ** 2 + e22 ** 2) / a ** 2
            # second-order parts: E11, E12 wholly quadratic; E21 -> X_rem (<= rho/2); E22 -> (V-1/2)_rem + quadratics
            s11 = e11
            s12 = e12
            s21 = rho / 2
            s22 = rho / 2 + 2 * vb ** 2 + 2 * xb ** 2
            m2 = iv.sqrt(s11 ** 2 + s12 ** 2 + s21 ** 2 + s22 ** 2) / a ** 2
            # omega second-order parts: 2 (X_rem/t) J Z_t - 2 (Y_rem/t) J Z_th, |Z_t| + |Z_th| <= sqrt2 E
            c2 = iv.sqrt(2) * rho / a + d * m2
            K = 2 * iv.sqrt(2) * m_om + d2 * m_Mr
            out[tag] = dict(vb=up(vb), xb=up(xb), m_om=up(m_om), m_Mr=up(m_Mr), m2=up(m2), c2=up(c2), K=up(K))
        at = E5 * eps * (r1 + 2 * lam * r2) + rho_loc / (2 * a)
        out["a_t_loc"] = up(at)
        out["a_th_loc"] = up(at)
        Bc = L["constants"]
        out["B1"] = dict(K_loc=Bc["K_loc"], K_s=Bc["K_s"], m_om_loc=Bc["m_om_loc"], m_om=Bc["m_om"], m_Mr_loc=Bc["m_Mr_loc"],
                         m_Mr=Bc["m_Mr"], c2_loc=Bc["c2_loc"], c2_full=Bc["c2_full"], r1=Bc["r1"], r2=Bc["r2"])
        out["B1_covers_TC"] = dict(
            K_loc=bool(Bc["K_loc"] >= out["loc"]["K"] * (1 - 1e-12)), K_s=bool(Bc["K_s"] >= out["full"]["K"] * (1 - 1e-12)),
            m_Mr_loc=bool(Bc["m_Mr_loc"] >= out["loc"]["m_Mr"] * (1 - 1e-12)),
            c2_loc=bool(Bc["c2_loc"] >= out["loc"]["c2"] * (1 - 1e-12)),
            c2_full=bool(Bc["c2_full"] >= out["full"]["c2"] * (1 - 1e-12)),
            m_om_loc=bool(Bc["m_om_loc"] >= out["loc"]["m_om"] * (1 - 1e-12)))
        rows[s] = out
    # Bessel-flat comparison: rigorous Gronwall bound for k >= 30, and the numeric values (control)
    Qmax = (1 / a - 1 / c) / 4
    bound30 = Qmax * iv.exp(Qmax / 30)
    ks = list(range(30, 99))
    worst_phi, worst_green = mp.mpf(0), mp.mpf(0)
    am, cm = mp.mpf(2), mp.mpf(2) + mp.pi / 2
    for k in ks:
        # data at a (the eps phi wave): z(c) = (pi/2) sqrt(c a) [J0(ka) Y0(kc) - Y0(ka) J0(kc)]
        zc = mp.pi / 2 * mp.sqrt(cm * am) * (mp.besselj(0, k * am) * mp.bessely(0, k * cm)
                                             - mp.bessely(0, k * am) * mp.besselj(0, k * cm))
        e = abs(zc - mp.sin(k * (cm - am)) / k) * k * k
        worst_phi = max(worst_phi, e)
        for i in range(0, 41):
            tau = am + (cm - am) * i / 40
            z = mp.pi / 2 * mp.sqrt(cm * tau) * (mp.besselj(0, k * tau) * mp.bessely(0, k * cm)
                                                 - mp.bessely(0, k * tau) * mp.besselj(0, k * cm))
            e2 = abs(z - mp.sin(k * (cm - tau)) / k) * k * k
            worst_green = max(worst_green, e2)
    # B1's use: y_k(c) = sqrt(a/c)(sin(kd)/k + e_k) and Green-flat correction 0.0575/k^2, all k in 30..98
    res = dict(levels={str(s): rows[s] for s in rows},
               bessel=dict(Q_max=up(Qmax), gronwall_bound_k_ge_30=up(bound30), B1_constants=[0.0574, 0.0575],
                           holds=bool(bound30.b < 0.0574),
                           numeric_max_k2_e_phi_k30_98=float(worst_phi), numeric_max_k2_green_k30_98=float(worst_green)),
               mode_energy="p_k'^2 + k^2 p_k^2 nonincreasing on [a, c]: |p1|, |p1'| <= 1; |p2| <= 1, |p2'| <= 2",
               meta=dict(platform=platform.platform(), mpmath=mpmath.__version__, argv=sys.argv))
    txt = json.dumps(res, indent=1)
    print(txt)
    open(outp, "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
