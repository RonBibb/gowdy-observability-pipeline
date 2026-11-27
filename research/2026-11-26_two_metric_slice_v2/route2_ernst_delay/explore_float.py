"""Float64 orientation scan (not a certificate) of the reverse inequality and a gauge-transported variant.

Flat (eq. ernst-reverse):    sqrt((1-s_2d)/2)  >  2(exp(2d(d D0 + D1)) - 1)
Gauge variant (temporal gauge anchored at c, phi_c(th) = A sin(k0 th)/k0, A = q eps u'(c)):
    s~_2d uses the angle Dpsi + phi_c(th+2d) - phi_c(th);  omega~_t = 0;
    |omega~_th| <= e_c + (c-t) Fmax,  |d_th omega~_th| <= e'_c + (c-t) Gmax,
    D~1 = 2 sup|omega~|,  D~0 = sup ||M~ + omega~_th^2 I - (d_th omega~_th) J||.
Samples only; every sup here is a lower estimate of the true sup.
Usage: python -B explore_float.py > explore_float.json
"""
import json
import math
import sys

import numpy as np
from scipy.special import j0, j1, y0, y1

A_, K0, EPS, G_, Q_ = 1.6, 4, 0.12, 0.55, 0.37
if len(sys.argv) > 1:
    EPS = float(sys.argv[1])
SIG = math.hypot(G_, Q_)


def seed(t):
    Aa, Ba = j0(K0 * A_), y0(K0 * A_)
    u = math.pi / 2 * (Aa * y0(K0 * t) - Ba * j0(K0 * t))
    up = math.pi * K0 / 2 * (-Aa * y1(K0 * t) + Ba * j1(K0 * t))
    return u, up


def fields(t, th):
    u, up = seed(t)
    upp = -up / t - K0 ** 2 * u
    x = K0 * th
    cs, sn = np.cos(x), np.sin(x)
    w, wt, wth = EPS * u * cs, EPS * up * cs, -EPS * K0 * u * sn
    wtt, wthth, wtth = EPS * upp * cs, -EPS * K0 ** 2 * u * cs, -EPS * K0 * up * sn
    ex, emx = np.exp(SIG * w), np.exp(-SIG * w)
    F = ((1 + G_ / SIG) * ex + (1 - G_ / SIG) * emx) / 2
    Pw = ((SIG + G_) * ex - (SIG - G_) * emx) / (2 * F)
    Pww = SIG ** 2 - Pw ** 2
    Pt, Pth = -Pw * wt - 1 / t, -Pw * wth
    om_t, om_th = Q_ * wth / F, Q_ * wt / F
    Gq = wt / t + Pw * (wt ** 2 - wth ** 2)
    Ftth = -Q_ * Gq / F
    Gq_th = wtth / t + Pww * wth * (wt ** 2 - wth ** 2) + Pw * (2 * wt * wtth - 2 * wth * wthth)
    dFtth = -Q_ * (Gq_th - Gq * Pw * wth) / F
    return dict(u=u, up=up, F=F, Pw=Pw, Pt=Pt, Pth=Pth, om_t=om_t, om_th=om_th, Ftth=Ftth, dFtth=dFtth, x=x)


def m0_parts(t, f):
    """Return ||M0|| and the gauge-invariant (E, R) of Mtilde = I/(4t^2) - (|Ut|^2 I - Ut Ut^T) + (|Uth|^2 I - Uth Uth^T)."""
    Pt, Pth, wt, wth = f["Pt"], f["Pth"], f["om_t"], f["om_th"]
    s = -wt / t - Pt * wt + Pth * wth
    # Mtilde entries
    m11 = 1 / (4 * t * t) - wt ** 2 + wth ** 2
    m22 = 1 / (4 * t * t) - Pt ** 2 + Pth ** 2
    m12 = Pt * wt - Pth * wth
    E = (m11 + m22) / 2
    R = np.sqrt(((m11 - m22) / 2) ** 2 + m12 ** 2)
    # M0 = Mtilde + s J - (wt^2 - wth^2) I
    E0 = E - (wt ** 2 - wth ** 2)
    M0 = np.sqrt(E0 ** 2 + s ** 2) + R
    return M0, E, R


def tangent(t, th):
    f = fields(t, th)
    return -f["Pw"] * (-EPS * K0 * f["u"] * np.sin(f["x"])), f["om_th"], f


def scan(d, n_th=1 << 15, n_t=64):
    a, c = A_, A_ + d
    th = 2 * np.pi * np.arange(n_th) / n_th / K0          # one period of the background
    U1, U2, fc = tangent(c, th)
    V1, V2, _ = tangent(c, th + 2 * d)
    nu, nv = np.hypot(U1, U2), np.hypot(V1, V2)
    cosD = (U1 * V1 + U2 * V2) / (nu * nv)
    sinD = (U1 * V2 - U2 * V1) / (nu * nv)
    s2d = float(np.max(np.abs(cosD)))
    lhs_flat = float(np.min(np.sqrt(sinD ** 2 / (2 * (1 + np.abs(cosD))))))
    # gauge: phi_c = A sin(k0 th)/k0, A = q eps u'(c)
    Ac = Q_ * EPS * fc["up"]
    dphi = 2 * Ac / K0 * np.cos(K0 * th + K0 * d) * np.sin(K0 * d)
    cg = cosD * np.cos(dphi) - sinD * np.sin(dphi)
    sg = sinD * np.cos(dphi) + cosD * np.sin(dphi)
    lhs_gauge = float(np.min(np.sqrt(sg ** 2 / (2 * (1 + np.abs(cg))))))
    i_min = int(np.argmin(sg ** 2 / (2 * (1 + np.abs(cg)))))
    # exact spatial transport angle (phi_c' = om_th(c) - mean) by trapezoid quadrature on a fine grid
    thq = 2 * np.pi * np.arange(n_th * 8) / (n_th * 8) / K0
    om_c = fields(c, thq)["om_th"]
    mu = float(np.mean(om_c))
    # cumulative integral of om_c - mu over one period
    cum = np.concatenate([[0.0], np.cumsum((om_c - mu)) * (thq[1] - thq[0])])[:-1]
    per = 2 * np.pi / K0

    def phi_exact(x):
        y = np.mod(x, per)
        return np.interp(y, thq, cum, period=per)
    dphi_ex = phi_exact(th + 2 * d) - phi_exact(th)
    ce = cosD * np.cos(dphi_ex) - sinD * np.sin(dphi_ex)
    se = sinD * np.cos(dphi_ex) + cosD * np.sin(dphi_ex)
    lhs_exact_transport = float(np.min(np.sqrt(se ** 2 / (2 * (1 + np.abs(ce))))))
    signed_min, signed_max = float(np.min(se)), float(np.max(se))
    # slab sups (sampled)
    ts = a + d * np.linspace(0, 1, n_t + 1)
    thc = 2 * np.pi * np.arange(2048) / 2048 / K0
    D0 = D1 = Fmax = Gmax = 0.0
    Mt_sup = []
    for t in ts:
        f = fields(t, thc)
        M0, E, R = m0_parts(t, f)
        D0 = max(D0, float(np.max(M0)))
        D1 = max(D1, float(2 * np.max(np.hypot(f["om_t"], f["om_th"]))))
        Fmax = max(Fmax, float(np.max(np.abs(f["Ftth"]))))
        Gmax = max(Gmax, float(np.max(np.abs(f["dFtth"]))))
        Mt_sup.append((t, E, R))
    fcc = fields(c, thc)
    e_c = float(np.max(np.abs(fcc["om_th"] - Ac * np.cos(K0 * thc))))
    # d/dth (om_th(c) - A cos(k0 th)) numerically by spectral derivative
    g = fcc["om_th"] - Ac * np.cos(K0 * thc)
    kk = np.fft.fftfreq(thc.size, d=1.0 / thc.size) * K0
    ep_c = float(np.max(np.abs(np.real(np.fft.ifft(1j * kk * np.fft.fft(g))))))
    D1g = 2 * (e_c + d * Fmax)
    D0g = 0.0
    for t, E, R in Mt_sup:
        om = e_c + (c - t) * Fmax
        dom = ep_c + (c - t) * Gmax
        D0g = max(D0g, float(np.max(np.sqrt((np.abs(E) + om ** 2) ** 2 + dom ** 2) + R)))
    rhs_flat = 2 * (math.exp(2 * d * (d * D0 + D1)) - 1)
    rhs_gauge = 2 * (math.exp(2 * d * (d * D0g + D1g)) - 1)
    return dict(d=d, s2d=s2d, lhs_flat=lhs_flat, D0=D0, D1=D1, rhs_flat=rhs_flat, ratio_flat=lhs_flat / rhs_flat,
                lhs_gauge=lhs_gauge, theta_min_gauge=float(th[i_min]), D0g=D0g, D1g=D1g, e_c=e_c, ep_c=ep_c,
                Fmax=Fmax, Gmax=Gmax, rhs_gauge=rhs_gauge, ratio_gauge=lhs_gauge / rhs_gauge,
                lhs_exact_transport=lhs_exact_transport, sin_transport_signed_range=[signed_min, signed_max],
                mu_c=mu, min_norm_U=float(np.min(np.hypot(U1, U2))))


if __name__ == "__main__":
    ds = sorted(set([0.0005, 0.0008, 0.001, 0.0011, 0.00115, 0.0012, 0.00125, 0.0013, 0.0015, 0.002, 0.003, 0.004,
                     0.006, 0.008, 0.009, 0.0095, 0.01, 0.012, 0.015, 0.02, 0.03, 0.05, 0.0646178464212837, 0.1,
                     0.15, 0.18904719148586374, 0.22, 0.25, 0.28, 0.3, 0.32, 0.34, 0.35, 0.36, 0.37, 0.375]))
    print(json.dumps({"eps": EPS, "rows": [scan(d) for d in ds]}, indent=1))
