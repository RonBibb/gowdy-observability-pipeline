"""Route QB (wave C), step (ii): rigorous upper bound on the gain of an explicit transverse packet at the frozen point
lam = 3/100, eps = 1e-4, d = pi/2 (configuration D), hence a rigorous lower bound on the true inverse constants C_s.

Input f = (0, w), w = sin(k0 th) sin^{2n}(th) [env = 'sin'] or sin(k0 th) cos^{2n}(th) [env = 'cos'], k0 even, so
w = sum_m b_m sin(m th) over even m with exact rational b_m (odd and pi-periodic: the momentum constraint holds exactly
and every mode lies in the eps = 0 kernel at d = pi/2). Requires min m >= 4.
Readings (RESULTS section 2 norms) = eps x (first-order readings, explicit) + O(eps^2) remainder (bounded), plus the
exact initial reading dlambda_th(a) = -2a eps e^{1/5} e^{eps h} (cos th + 2 lam cos 2th) w. First order (route M2's
linearization, as validated for sin 64 th in b1_qb_first_order.py against the float evolution):
  p1 modes cos(k th), k = m +- 1, m +- 2: sum_m b_m int sqrt(tau/c) sin(k(c-tau))/k 2 e^{2P_h} e^{-P_h(a)} s_{m,k} dtau,
  q1 modes sin(k th): sum_m b_m [int sin(k(c-tau))/k e^{-P_h(a)} u_{m,k} dtau + sin(kd)/k data_{m,k}],
  V(c) = (p1, e^{P_h(c)} q1)(c); dlambda_th(c) = d_th p1(c) + sum_m 2c lam e^{2P_h(c)} e^{-P_h(a)} b_m cos(m d) at m +- 2.
Errors: midpoint quadrature (c-a)h^2/24 sup|f''| from interval jets; Bessel-Green comparison 0.0575/k^2; the O(eps^2)
remainder R_2 as in b1_qb_bracket_sharp.py with E_s(W) <= B d (2 a_t + 2 a_th + m_Mr) E_s(Z_h) e^{B K_s d}.
Option CANCEL = 1: add the longitudinal correction f_P = eps phi, phi = sum_k phi_k cos(k th) over the odd output modes
k, phi_k = -A_k(mid)/y_k^fl with y_k^fl = sqrt(a/c) sin(k d)/k, so that the order-0 Bessel response of eps phi cancels the
first-order P-reading at the odd modes: residual A_k + phi_k y_k(c) with y_k(c) = sqrt(a/c)(sin(kd)/k + e_k),
|e_k| <= 0.0574/k^2 (route 2's comparison). The correction is O(eps): it changes dlambda_th(a) only at O(eps^2) (bounded),
keeps the momentum constraint (phi even, P_th(a) odd), and enters the O(eps^2) remainder through its own energy.
usage: python -B b1_qb_packet_cert.py K0 N ENV NQ [CANCEL] > out/qb_packet_cert_<..>.json
"""
import json
import math
import os
import sys
import time
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)
sys.path.insert(0, os.path.join(H2C, "inputs"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import A_IV, E5, EP0, ZERO, iv, ivq, up, down, TJ, trig_jet, w as wfun  # noqa: E402
from h2_homog import Mode  # noqa: E402
import b1_constants as BC  # noqa: E402

LAMQ = Fraction(3, 100)
EPS = Fraction(1, 10000)


def packet_coeffs(k0, n, env):
    """Exact sine coefficients b_m of sin(k0 th) * sin^{2n} th (or cos^{2n} th)."""
    # sin^{2n} = 2^{-2n} [C(2n,n) + 2 sum_j (-1)^j C(2n, n-j) cos(2j th)];  cos^{2n}: same without (-1)^j
    cj = {0: Fraction(math.comb(2 * n, n), 4 ** n)}
    for j in range(1, n + 1):
        sgn = (-1) ** j if env == "sin" else 1
        cj[j] = Fraction(2 * sgn * math.comb(2 * n, n - j), 4 ** n)
    b = {}
    for j, cv in cj.items():
        if j == 0:
            b[k0] = b.get(k0, 0) + cv
            continue
        for m, f in ((k0 + 2 * j, Fraction(1, 2)), (k0 - 2 * j, Fraction(1, 2))):
            if m > 0:
                b[m] = b.get(m, 0) + cv * f
            elif m < 0:
                b[-m] = b.get(-m, 0) - cv * f
    return {m: v for m, v in b.items() if v != 0}


def main(k0, n, env, NQ, cancel=False):
    t0 = time.time()
    bco = packet_coeffs(k0, n, env)
    ms = sorted(bco)
    assert min(ms) >= 4 and all(m % 2 == 0 for m in ms)
    a = A_IV
    d = iv.pi / 2
    c = a + d
    L = ivq(LAMQ)
    e = ivq(EPS)
    jmax = int((float(d.b) + 0.5) // 0.25) + 1
    m1, m2 = Mode(1, 1, 0, jmax), Mode(2, 1, 0, jmax)
    ePa = 1 / E5
    EPc = E5 * iv.sqrt(2 / c)
    e2c = EPc ** 2
    h = d / NQ
    shifts = (-2, -1, 1, 2)
    # accumulate cosine coefficients of p1(c) and sine coefficients of q1(c) (per unit eps)
    Pc, Qc, Perr, Qerr, absP = {}, {}, {}, {}, {}
    for m in ms:
        for sh in shifts:
            k = m + sh
            Pc.setdefault(k, ZERO); Qc.setdefault(k, ZERO); Perr.setdefault(k, ZERO); Qerr.setdefault(k, ZERO)
            absP.setdefault(k, ZERO)
    for j in range(NQ):
        x = h * (j + iv.mpf(1) / 2)
        tau = a + x
        p1v, dp1v = m1.at(x)
        p2v, dp2v = m2.at(x)
        q1, dq1 = iv.cos(x), -iv.sin(x)
        q2, dq2 = iv.cos(2 * x), -2 * iv.sin(2 * x)
        e2Ph = iv.exp(ivq(Fraction(2, 5))) * 2 / tau
        sq = iv.sqrt(tau / c)
        for m in ms:
            bm = ivq(bco[m])
            cm, sm = iv.cos(m * x), iv.sin(m * x)
            sP = {-1: (dq1 * cm - q1 * sm) / 2, 1: (-dq1 * cm - q1 * sm) / 2,
                  -2: L * (dq2 * cm - 2 * q2 * sm) / 2, 2: L * (-dq2 * cm - 2 * q2 * sm) / 2}
            uQ = {1: -dp1v * cm - p1v * sm, -1: -dp1v * cm + p1v * sm,
                  2: -L * dp2v * cm - 2 * L * p2v * sm, -2: -L * dp2v * cm + 2 * L * p2v * sm}
            for sh in shifts:
                k = m + sh
                gk = iv.sin(k * (c - tau)) / k
                ampP = sq * 2 * e2Ph * ePa * sP[sh]
                Pc[k] += bm * gk * ampP * h
                absP[k] += abs(bm * ampP) * h
                Qc[k] += bm * gk * ePa * uQ[sh] * h
    # second-derivative bounds (interval jets, 32 coarse boxes), per (m, shift)
    nb = 32
    for jb in range(nb):
        X = iv.mpf([(d * jb / nb).a, (d * (jb + 1) / nb).b])
        T = a + X
        cx, sx = trig_jet("cos", 1, X, 2), trig_jet("sin", 1, X, 2)
        c2x, s2x = trig_jet("cos", 2, X, 2), trig_jet("sin", 2, X, 2)
        Tj = TJ([T, iv.mpf(1), ZERO])
        e2Ph = Tj.pow(iv.mpf(-1)) * (iv.exp(ivq(Fraction(2, 5))) * 2)
        sq = Tj.pow(iv.mpf(1) / 2) * (1 / iv.sqrt(c))
        y1, dy1 = m1.at(X)
        y2, dy2 = m2.at(X)
        P1 = TJ([y1, dy1, (-dy1 / T - y1) / 2])
        P2 = TJ([y2, dy2, (-dy2 / T - 4 * y2) / 2])
        ddd1 = abs(dy1) / T ** 2 + abs(-dy1 / T - y1) / T + abs(dy1)
        ddd2 = abs(dy2) / T ** 2 + abs(-dy2 / T - 4 * y2) / T + 4 * abs(dy2)
        dP1 = TJ([dy1, -dy1 / T - y1, iv.mpf([-ddd1.b, ddd1.b]) / 2])
        dP2 = TJ([dy2, -dy2 / T - 4 * y2, iv.mpf([-ddd2.b, ddd2.b]) / 2])
        for m in ms:
            bm = abs(ivq(bco[m]))
            cm, sm = trig_jet("cos", m, X, 2), trig_jet("sin", m, X, 2)
            aP = {-1: (sx * (-1) * cm - cx * sm) * (iv.mpf(1) / 2), 1: (sx * cm - cx * sm) * (iv.mpf(1) / 2),
                  -2: (s2x * (-2) * cm - c2x * sm * 2) * (L / 2), 2: (s2x * 2 * cm - c2x * sm * 2) * (L / 2)}
            aQ = {1: dP1 * cm * (-1) - P1 * sm, -1: dP1 * cm * (-1) + P1 * sm,
                  2: dP2 * cm * (-L) - P2 * sm * (2 * L), -2: dP2 * cm * (-L) + P2 * sm * (2 * L)}
            for sh in shifts:
                k = m + sh
                skj = TJ([iv.sin(k * (c - T)), -k * iv.cos(k * (c - T)), -k * k * iv.sin(k * (c - T)) / 2]) * (iv.mpf(1) / k)
                fP = sq * skj * e2Ph * aP[sh] * (2 * ePa)
                fQ = skj * aQ[sh] * ePa
                Perr[k] = iv.mpf(max(Perr[k].b, 0.0)) + 0 * ZERO   # placeholder to keep keys
                vP = bm * d * h ** 2 / 24 * abs(fP.der(2))
                vQ = bm * d * h ** 2 / 24 * abs(fQ.der(2))
                Perr[(k, m, 'P', jb)] = vP
                Qerr[(k, m, 'Q', jb)] = vQ
    # reduce error tables: per (k, m) the max over boxes, then the sum over m
    errP = {k: ZERO for k in Pc}
    errQ = {k: ZERO for k in Qc}
    best = {}
    for key, v in list(Perr.items()):
        if isinstance(key, tuple):
            k, m = key[0], key[1]
            best[(k, m, 'P')] = iv.mpf(max(best.get((k, m, 'P'), ZERO).b, v.b))
    for key, v in list(Qerr.items()):
        if isinstance(key, tuple):
            k, m = key[0], key[1]
            best[(k, m, 'Q')] = iv.mpf(max(best.get((k, m, 'Q'), ZERO).b, v.b))
    for (k, m, t), v in best.items():
        if t == 'P':
            errP[k] += v
        else:
            errQ[k] += v
    # data term and Bessel correction, the second dlambda term
    lc_extra = {k: ZERO for k in Pc}
    for m in ms:
        bm = ivq(bco[m])
        for sh in shifts:
            k = m + sh
            coef = -ePa * bm / 2 if abs(sh) == 1 else -ePa * L * bm / 2
            Qc[k] += iv.sin(k * d) / k * coef
            if abs(sh) == 2:
                lc_extra[k] += 2 * c * L * e2c * ePa * bm * iv.cos(m * d)
    A, Bq = {}, {}
    for k in Pc:
        bes = iv.mpf(0.0575 * 1.0001) / iv.mpf(k) ** 2 * absP[k]
        A[k] = Pc[k] + iv.mpf([-1, 1]) * (errP[k].b + bes.b)
        Bq[k] = Qc[k] + iv.mpf([-1, 1]) * errQ[k].b
    ks = sorted(A)
    phi = {}
    if cancel:
        sac = iv.sqrt(a / c)
        for k in ks:
            if k % 2 == 1:
                yfl = sac * iv.sin(k * d) / k
                Amid = iv.mpf(float(A[k].mid)) if hasattr(A[k], 'mid') else iv.mpf((float(A[k].a) + float(A[k].b)) / 2)
                ph = -Amid / yfl
                ek = iv.mpf([-0.0574 * 1.0001, 0.0574 * 1.0001]) / iv.mpf(k) ** 2
                yk = sac * (iv.sin(k * d) / k + ek)
                A[k] = A[k] + ph * yk
                phi[k] = ph
    # background for the remainder and the crude W bound
    D = d
    bg = LB.Bg(EPS, LAMQ, D, D, smax=3, mode_cls=Mode)
    Bh = iv.exp(iv.mpf(1) / 2)
    sa_c = iv.sqrt(a / c)
    p1c, dp1c = bg.m1.at(D)
    p2c, dp2c = bg.m2.at(D)
    levels = []
    for s in range(4):
        wsq = lambda k: (1 + iv.mpf(k) ** 2) ** s
        nw2 = sum((ivq(bco[m]) ** 2 * wsq(m) / 2 for m in ms), ZERO)
        nw = iv.sqrt(nw2)
        V2 = sum((A[k] ** 2 * (1 + iv.mpf(k) ** 2) ** (s + 1) / 2 for k in ks), ZERO) + \
            sum(((EPc * Bq[k]) ** 2 * (1 + iv.mpf(k) ** 2) ** (s + 1) / 2 for k in ks), ZERO)
        L2 = sum(((-k * A[k] + lc_extra[k]) ** 2 * wsq(k) / 2 for k in ks), ZERO)
        V1 = iv.sqrt(V2) / nw
        L1 = iv.sqrt(L2) / nw
        # initial reading: (cos th + 2 lam cos 2th) w, exact sine coefficients
        g = {}
        for m in ms:
            bm = ivq(bco[m])
            for sh, f in ((1, iv.mpf(1) / 2), (-1, iv.mpf(1) / 2), (2, L), (-2, L)):
                kk = m + sh
                if kk > 0:
                    g[kk] = g.get(kk, ZERO) + bm * f
                elif kk < 0:
                    g[-kk] = g.get(-kk, ZERO) - bm * f
        g2 = sum((v ** 2 * wsq(kk) / 2 for kk, v in g.items()), ZERO)
        hB = wfun(s, 1) + L * wfun(s, 2)
        Ra = 2 * a * E5 * iv.exp(e * hB) * iv.sqrt(g2) / nw          # per unit eps
        # remainder: crude E_s(W) and R_2 (per unit ||w||)
        rho_s = bg.rho[s]
        Ks, m_om, m_Mr = BC.wiener_K(bg, s)
        Gs = Bh * iv.exp(Bh * D * Ks)
        phin = iv.sqrt(sum((ph ** 2 * wsq(k) / 2 for k, ph in phi.items()), ZERO)) / nw if phi else ZERO
        Ra = Ra + 2 * a * e * phin * (wfun(s, 1) + 2 * L * wfun(s, 2))       # dlambda_th(a) from eps phi (per unit eps)
        r1 = max(float(up(iv.sqrt(wsq(m + 1)) / iv.sqrt(wsq(m)))) for m in ms)
        r2 = max(float(up(iv.sqrt(wsq(m + 2)) / iv.sqrt(wsq(m)))) for m in ms)
        r1, r2 = iv.mpf(r1), iv.mpf(r2)
        at = E5 * e * (r1 + L * 2 * r2) + rho_s / (2 * a)
        ath = E5 * e * (r1 + 2 * L * r2) + rho_s / (2 * a)
        EZh = sa_c
        EZphi = Bh * sa_c * e * phin * (1 + d)                 # order-0 energy of the eps phi wave (q-weighted)
        EW = Bh * D * (2 * at + 2 * ath + m_Mr) * EZh * iv.exp(Bh * Ks * D) + EZphi
        S = LB.lin_sum(s, L)
        vbar = e * bg.c2 * S + rho_s / 2
        xbar = e * EP0 * iv.sqrt(bg.c2) * S + rho_s / 2
        sig2 = rho_s / 4 + 2 * vbar * xbar
        S22_2 = rho_s / 2 + 2 * vbar ** 2 + 2 * xbar ** 2
        S11_2 = 4 * xbar ** 2
        m2c = iv.sqrt(S11_2 ** 2 + 2 * (2 * sig2) ** 2 + S22_2 ** 2) / a ** 2
        c2s = 2 * rho_s / a + D * m2c
        ER2 = Gs * D * (c2s * EZh + Ks * EW + Ks * EZphi) * iv.exp(Gs * Ks * D)
        EPcB = EPc
        Wlin = c * e * (abs(p1c) * wfun(s, 1) + 2 * L * abs(p2c) * wfun(s, 2))
        Ylin = c * EPcB * e * (abs(iv.cos(D)) * wfun(s, 1) + 2 * L * abs(iv.cos(2 * D)) * wfun(s, 2))
        vlin = c * e * (abs(dp1c) * wfun(s, 1) + L * abs(dp2c) * wfun(s, 2))
        Xlin = c * EPcB * e * (abs(iv.sin(D)) * wfun(s, 1) + 2 * L * abs(iv.sin(2 * D)) * wfun(s, 2))
        Uth1, Ut1 = (Wlin + Ylin) / c, (vlin + Xlin) / c
        Ur = rho_s / c
        EZ1 = EW + ER2

        def Bn(Uth, Ut, E_):
            return 2 * c * (Uth * (E_ + D * E_ / (2 * c) + m_om * D * E_) + Ut * (D * E_ + m_om * D * E_))

        rem = Bn(Uth1, Ut1, EZ1) + Bn(Ur, Ur, EZh + EZ1) + Bn(Uth1 + Ur, iv.mpf(1) / 2 / c + Ut1 + Ur, ER2)
        RV = e * V1 + D * ER2
        RC = e * L1 + rem
        RA = e * Ra
        gain = RV + RC + RA
        levels.append(dict(s=s, phi_norm_ratio=float(up(phin)), V_first_order_over_eps=[float(down(V1)), float(up(V1))],
                           dlambda_c_first_order_over_eps=[float(down(L1)), float(up(L1))],
                           dlambda_a_over_eps_upper=float(up(Ra)), R2_over_eps_upper=float(up(ER2 / e)),
                           remainder_dlambda_c_over_eps_upper=float(up(rem / e)),
                           gain_over_eps_upper=float(up(gain / e)), C_s_true_lower=float(down(1 / gain))))
    return dict(point=dict(lam="3/100", eps="1/10000", d="pi/2", configuration="D"),
                input=dict(k0=k0, n=n, env=env, modes=[int(m) for m in ms], coefficients={str(m): str(bco[m]) for m in ms},
                           cancel=cancel, phi_cos_coefficients={str(k): [float(down(v)), float(up(v))] for k, v in phi.items()}),
                NQ=NQ, levels=levels, wall_seconds=time.time() - t0,
                label="interval-certified upper bound on the gain of one explicit input; C_s_true_lower is a rigorous "
                      "lower bound on the best linear inverse constant at the frozen point")


if __name__ == "__main__":
    a = sys.argv
    print(json.dumps(main(int(a[1]), int(a[2]), a[3], int(a[4]), len(a) > 5 and a[5] == "1"), indent=1))
