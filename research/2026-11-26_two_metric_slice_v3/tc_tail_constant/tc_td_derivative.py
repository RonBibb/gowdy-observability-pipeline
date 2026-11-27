#!/usr/bin/env python3
"""Route TD (wave D): directional derivative of the tail map along B1's admissible packet at the frozen point
(lam = 3/100, eps = 1e-4, d = pi/2), and a certified lower bound on one dual-norm-one functional of q, per unit
||w||_{H^3} (B1's normalization), divided by B1's certified gain bound. Derivation: NOTES.md (wave D) and TC_REVIEW.md
section 9. Everything is mpmath.iv (outward rounding, 40 digits) on exact or enclosed inputs.

Variables (tau = -log t, r = tau - tau0, t = a e^{-r}, a = 2, v* = 1/2): Z = (Vt, W, X, Y), Vt = V - v*.
  Z' = L0 Z + B(Z, Z),  B(Z,Z) = (X^2 - Y^2, 0, -Vt X + W Y, Vt Y - W X),  q = Q(tau0) + int e^{-P} X dr.
L0 (eps = 0 linearization) is block diagonal; per Fourier mode the (Vt, W) block norm is non-increasing and the
(X, Y) block norm decays exactly as e^{-r/2} (v* = 1/2).
Packet: f = (dP_t, e^P dQ_t)(a) = (eps phi, w), zeta(0) = (-a eps phi, 0, -a w, 0).
Usage: python -B tc_td_derivative.py QB_SUMMARY_JSON out/td_derivative.json
"""
import json
import math
import platform
import sys
from fractions import Fraction as Fr

import mpmath
from mpmath import iv

iv.dps = 40


def q(x):
    x = Fr(x)
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)


def up(x):
    v = float(x.b)
    return v if mpmath.mpf(v) >= x.b else math.nextafter(v, math.inf)


def down(x):
    v = float(x.a)
    return v if mpmath.mpf(v) <= x.a else math.nextafter(v, -math.inf)


def hi(x):
    return iv.mpf(x.b)


def main(qb_path, out_path):
    qb = json.load(open(qb_path))
    bi = qb["task2_bracket"]["best_input"]
    w = {int(k): q(Fr(v)) for k, v in bi["w_sine_coefficients_exact"].items()}
    phi = {int(k): iv.mpf([v[0], v[1]]) for k, v in bi["phi_cos_coefficients_enclosure"].items()}
    a = q(2)
    eps = q(Fr(1, 10000))
    eta = q(Fr(3, 1000000))
    vs = q(Fr(1, 2))
    G = iv.mpf("1.265711")                        # B1's saved upper endpoint 1.2657104426901316, rounded up
    br = lambda k: iv.sqrt(1 + iv.mpf(k) ** 2)
    one = iv.mpf(1)

    # ---- input norms (normalized coefficients: sine/cosine coefficient c gives |u_{+-k}| = |c|/2) ----
    nw = iv.sqrt(sum((c ** 2 * br(k) ** 6 / 2 for k, c in w.items()), iv.mpf(0)))       # ||w||_{H^3} (B1's nw)
    wL2 = iv.sqrt(sum((c ** 2 / 2 for c in w.values()), iv.mpf(0)))
    phL2 = hi(iv.sqrt(sum((c ** 2 / 2 for c in phi.values()), iv.mpf(0))))
    phH3 = hi(iv.sqrt(sum((c ** 2 * br(k) ** 6 / 2 for k, c in phi.items()), iv.mpf(0))))
    hH3 = hi(iv.sqrt(nw ** 2 + (eps * phH3) ** 2))

    # ---- eps = 0 response q0 (exact closed form): q0_k = -e^{-1/5} w_k sin(a k)/k, sine modes ----
    e15 = iv.exp(-q(Fr(1, 5)))
    q0 = {k: -e15 * c * iv.sin(a * k) / k for k, c in w.items()}
    q0L2 = iv.sqrt(sum((c ** 2 / 2 for c in q0.values()), iv.mpf(0)))
    q0Hm3 = iv.sqrt(sum((c ** 2 / br(k) ** 6 / 2 for k, c in q0.items()), iv.mpf(0)))
    q0H3 = iv.sqrt(sum((c ** 2 * br(k) ** 6 / 2 for k, c in q0.items()), iv.mpf(0)))
    s64 = iv.sin(a * 64)
    assert s64.a > 0 and q0[64].b < 0, "sign of the reference coefficient"
    sign1 = -1                                      # l1(u) = -<64>^3 b_64(u)/sqrt2, fixed from the reference response
    l1_q0 = sign1 * br(64) ** 3 * q0[64] / iv.sqrt(2)
    l3_q0 = q0L2 ** 2 / q0Hm3
    homog_mode64 = e15 * abs(s64) / 64              # eps = 0 transfer factor of a pure k = 64 input, any H^m

    # ---- background along the tail: Wiener bootstrap ----
    nV0 = a * (eps + 2 * eta)                        # W(W0), W0 = -a(eps sin th + 2 eta sin 2th); Vt(0) = 0
    d0 = a * iv.exp(q(Fr(1, 5))) * iv.exp(eps + eta) * (eps + 2 * eta)   # >= W(Y0), Y0 = a e^{P(a)} Q_th(a)
    NV = hi(nV0 + iv.mpf("1.01") * d0 ** 2)
    kap = vs - iv.sqrt(2) * NV
    close_bg = hi(nV0 + d0 ** 2 / (2 * kap))
    assert close_bg.b < NV.a and kap.a > 0, "background bootstrap"
    dP0 = eps + eta                                   # W(P(a) - 1/5)

    # ---- linearized correction E = zeta - zeta0 (L^2) ----
    aw = a * wL2
    aphi = a * eps * phL2
    sig = iv.sqrt(2) * NV                             # sup(|Vt| + |W|) of the background
    mu = vs - kap                                     # e^{r/2} n_X(r) <= d0 e^{mu r}
    lam = sig + mu
    c2 = kap + vs - lam
    assert c2.a > 0
    # X1 (1 - 2 sqrt2 d0^2/c2^2) = sig aw + sqrt2 d0 aphi + 2 sqrt2 d0^2 aw/(kap + 1/2)
    den = 1 - 2 * iv.sqrt(2) * d0 ** 2 / c2 ** 2
    assert den.a > 0
    X1 = hi((sig * aw + iv.sqrt(2) * d0 * aphi + 2 * iv.sqrt(2) * d0 ** 2 * aw / (kap + vs)) / den) * iv.mpf("1.000001")
    V1 = hi(2 * d0 * (aw / (kap + vs) + X1 / c2 ** 2)) * iv.mpf("1.000001")
    # supersolution checks: X1 >= sig aw + sqrt2 d0 (aphi + V1);  V1 >= 2 d0 (aw/(kap+1/2) + X1/c2^2)
    chkX = X1 - (sig * aw + iv.sqrt(2) * d0 * (aphi + V1))
    chkV = V1 - 2 * d0 * (aw / (kap + vs) + X1 / c2 ** 2)
    assert chkX.a > 0 and chkV.a > 0, "E supersolution"
    eP = e15 * iv.exp(dP0)
    Ta = e15 * aw * (iv.exp(dP0) / (1 - NV) - 1)
    g_b = 1 - NV - lam
    assert g_b.a > 0
    Tb = eP * X1 / g_b ** 2
    g_c = vs + kap - NV
    Tc = eP * d0 * (aphi + V1) / g_c ** 2
    Qc = hi(Ta + Tb + Tc)                             # >= ||q_corr||_{L^2}

    # ---- the two functionals, per unit ||w||_{H^3}, and the amplification bounds ----
    l1_lower = l1_q0 - br(64) ** 3 * Qc
    l3_lower = (q0L2 - Qc) * q0L2 / q0Hm3
    m1 = l1_lower / nw
    m3 = l3_lower / nw
    assert l1_lower.a > 0 and l3_lower.a > 0, "lower bounds must be positive"
    A1 = m1 / (G * eps)
    A3 = m3 / (G * eps)
    ceil1 = l1_q0 / nw / (G * eps)
    ceil3 = l3_q0 / nw / (G * eps)

    # ---- part 1: remainder of the directional derivative along f_bg + s h ----
    CZ = iv.exp(q(Fr(3, 64)))                         # TC T3: ||DeltaZ(r)||_{H^3} <= C_Z ||DeltaZ(0)||_{H^3}
    S3 = iv.mpf(1) + 2 * sum((1 / (1 + iv.mpf(k) ** 2) ** 3 for k in range(1, 2001)), iv.mpf(0)) \
        + 2 * iv.mpf([0, 1]) / (5 * iv.mpf(2000) ** 5)
    th = hi(iv.sqrt(S3) * CZ * a * hH3)               # sup|DeltaZ block| <= s th
    # s0: f_s inside the delta-ball with room, and sqrt2 s0 th <= 1e-3
    A3c = 8 * iv.sqrt(q(Fr(11, 3)))
    delta = q(Fr(1, 2)) / (16 * A3c)
    rho3 = iv.mpf("0.3181196003280059")
    rad = delta * iv.sqrt(1 - rho3 ** 2) / a
    s0 = min(float(down(rad / hH3)) / 2, float(down(iv.mpf("1e-3") / (iv.sqrt(2) * th))))
    s0 = iv.mpf(s0)
    lam1 = lam + iv.mpf("0.01")
    cr = 1 / (iv.e * iv.mpf("0.01"))                   # r e^{lam r} <= cr e^{lam1 r}
    Fw = aw + cr * X1
    lam2 = 2 * (sig + iv.sqrt(2) * s0 * th) + lam1
    assert (vs - lam2).a > 0 and (kap + vs - lam2).a > 0
    # Y2 (lam2 - sig - sqrt2 s0 th) >= sqrt2 d0 U2 + sqrt2 th Fw
    # U2 >= 2 d0 Y2/(kap + 1/2 - lam2) + th Fw/(1/2 - lam1) + s0 th Y2/(1/2 - lam2)
    gY = lam2 - sig - iv.sqrt(2) * s0 * th
    aU = 2 * d0 / (kap + vs - lam2) + s0 * th / (vs - lam2)
    bU = th * Fw / (vs - lam1)
    detY = gY - iv.sqrt(2) * d0 * aU
    assert detY.a > 0
    Y2 = hi((iv.sqrt(2) * d0 * bU + iv.sqrt(2) * th * Fw) / detY) * iv.mpf("1.000001")
    U2 = hi(aU * Y2 + bU) * iv.mpf("1.000001")
    chkY = Y2 * gY - (iv.sqrt(2) * d0 * U2 + iv.sqrt(2) * th * Fw)
    chkU = U2 - (aU * Y2 + bU)
    assert chkY.a > 0 and chkU.a > 0, "rho supersolution"
    # q-remainder: int e^{-1/5 - r/2 + dP0 + NV r} [ e^{-r/2} Y2 e^{lam2 r} + d0 e^{-kap r}(r U2 + r^2 th^2 e^{r s0 th}/2)
    #              + r th e^{r s0 th} e^{-r/2} (Fw e^{lam1 r} + s0 Y2 e^{lam2 r}) ] dr   (times s^2)
    gt = s0 * th
    i1 = Y2 / (1 - NV - lam2)
    i2 = d0 * (U2 / (vs + kap - NV) ** 2 + th ** 2 / (vs + kap - NV - gt) ** 3)
    i3 = th * (Fw / (1 - NV - gt - lam1) ** 2 + s0 * Y2 / (1 - NV - gt - lam2) ** 2)
    Crem = hi(eP * (i1 + i2 + i3))
    Cl1 = br(64) ** 3 * Crem
    Cl3 = Crem * q0L2 / q0Hm3
    s1_l1 = iv.mpf(float(down(iv.mpf("0.01") * l1_lower / Cl1)))   # below s1: remainder <= 1% of the linear term
    s1_l3 = iv.mpf(float(down(iv.mpf("0.01") * l3_lower / Cl3)))

    out = dict(
        point=dict(lam="3/100", eps="1/10000", d="pi/2", a=2, vstar="1/2", tau0="-log 2"),
        input=dict(description=bi["description"], norm="per unit ||w||_{H^3} (B1's nw)",
                   w_H3=[down(nw), up(nw)], w_L2=[down(wL2), up(wL2)], phi_L2_upper=up(phL2),
                   phi_H3_upper=up(phH3), h_H3_upper=up(hH3)),
        reference_eps0=dict(q0_64=[down(q0[64]), up(q0[64])], sin_128=[down(s64), up(s64)],
                            q0_L2=[down(q0L2), up(q0L2)], q0_Hm3=[down(q0Hm3), up(q0Hm3)],
                            q0_H3_over_w_H3=[down(q0H3 / nw), up(q0H3 / nw)],
                            l1_q0=[down(l1_q0), up(l1_q0)], l3_q0=[down(l3_q0), up(l3_q0)],
                            homogeneous_transfer_factor_mode64=[down(homog_mode64), up(homog_mode64)],
                            l1_q0_over_w_H3=[down(l1_q0 / nw), up(l1_q0 / nw)],
                            l3_q0_over_w_H3=[down(l3_q0 / nw), up(l3_q0 / nw)]),
        background=dict(nV0=up(nV0), nX0_upper=up(d0), NV_bar=up(NV), kappa_lower=down(kap),
                        bootstrap_closure=up(close_bg), dP0=up(dP0)),
        linear_correction=dict(sigma=up(sig), mu=up(mu), lam=up(lam), X1=up(X1), V1=up(V1),
                               Ta=up(Ta), Tb=up(Tb), Tc=up(Tc), q_corr_L2_upper=up(Qc),
                               q_corr_over_q0_L2=up(Qc / q0L2)),
        functionals=dict(
            l1=dict(definition="l1(u) = -<64>^3 b_64(u)/sqrt2, b_64 the sin(64 th) coefficient; sign fixed by q0_64 < 0",
                    lower=down(l1_lower), m_lower_per_w_H3=down(m1), amplification_lower=down(A1),
                    ceiling_eps0=up(ceil1)),
            l3=dict(definition="l3(u) = <u, q0>_{L^2}/||q0||_{H^-3}",
                    lower=down(l3_lower), m_lower_per_w_H3=down(m3), amplification_lower=down(A3),
                    ceiling_eps0=up(ceil3)),
            denominator="B1 gain/eps <= 1.265711 per unit ||w||_{H^3} at s = 3 (localized remainder norms)"),
        part1_remainder=dict(C_Z=up(CZ), S3_sqrt=up(iv.sqrt(S3)), theta=up(th), s0=float(s0), lam1=up(lam1),
                             lam2=up(lam2), Y2=up(Y2), U2=up(U2), C_rem_qL2=up(Crem), C_l1=up(Cl1), C_l3=up(Cl3),
                             s1_l1=float(s1_l1), s1_l3=float(s1_l3),
                             statement="for 0 < s <= s0: ||q_s - qbar - s DPhi(h)_q||_{L^2} <= C_rem s^2"),
        zero_control="mean of Pi_inf: Pi_tau = e^{-2tau} d_th(e^{2P} Q_th) has zero mean, and the initial change "
                     "-a e^{P(a)} w s has zero mean (e^{P(a)} even, w odd): the change is exactly 0 for every s",
        meta=dict(platform=platform.platform(), mpmath=mpmath.__version__, iv_dps=iv.dps, argv=sys.argv))
    txt = json.dumps(out, indent=1)
    print(txt)
    with open(out_path, "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
