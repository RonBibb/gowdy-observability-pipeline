"""Numerical kernel test of the reverse argument (float64, own implementation; numerically observed only).

Reversed time r = c - t:  Z_rr = Z_thth + 2 om_t J Z_r + 2 om_th J Z_th - M0 Z,  Z(0) = 0,  Z_r(0) = gamma n,
n the unit normal of U_th(c).  K_d : gamma -> q(D) Z(a),  q_k = max(1/d, |k|)  (the proof's weighted position).
The background is pi/2-periodic in th, so the problem splits into Bloch classes kappa = 4j + r (r = 0..3);
each class is solved on the reduced circle [0, pi/2).  Time stepping: integrating-factor (Lawson) RK4 with the
exact flat-wave propagator, so the step only has to resolve the bounded perturbation.

Reported per class: sigma_min(K_d) (true), the flat free value (sin(dD)/D (gamma n)), the gauge free value
(sin(dD)/D (gamma R(phi_c) n)), the correction norms ||K - K_free|| in the original frame and
||R(phi(a)) K - K~_free|| in the gauge frame, and where the weakest direction sits (angle, frequency).

Usage:
  python -B kernel_numerics.py svd <d> <N> <Mr> <steps> <classes e.g. 0123>   > out.json
  python -B kernel_numerics.py probe <d> <m_list comma> <Mr> <steps> <theta*|auto>   > out.json
"""
import json
import math
import platform
import sys
import time

import numpy as np
from scipy.special import j0, j1, y0, y1

A_, K0, EPS, G_, Q_ = 1.6, 4, 0.12, 0.55, 0.37
SIG = math.hypot(G_, Q_)
JJ = np.array([[0.0, -1.0], [1.0, 0.0]])
PER = 2 * math.pi / K0


def seed(t):
    Aa, Ba = j0(K0 * A_), y0(K0 * A_)
    return (math.pi / 2 * (Aa * y0(K0 * t) - Ba * j0(K0 * t)),
            math.pi * K0 / 2 * (-Aa * y1(K0 * t) + Ba * j1(K0 * t)))


def bg(t, th):
    u, up = seed(t)
    cs, sn = np.cos(K0 * th), np.sin(K0 * th)
    w, wt, wth = EPS * u * cs, EPS * up * cs, -EPS * K0 * u * sn
    F = np.cosh(SIG * w) + G_ / SIG * np.sinh(SIG * w)
    Pw = (SIG * np.sinh(SIG * w) + G_ * np.cosh(SIG * w)) / F
    Pt, Pth = -Pw * wt - 1.0 / t, -Pw * wth
    om_t, om_th = Q_ * wth / F, Q_ * wt / F
    s = -(om_t / t + Pt * om_t - Pth * om_th)
    m11 = 1 / (4 * t * t) - om_t ** 2 + om_th ** 2
    m22 = 1 / (4 * t * t) - Pt ** 2 + Pth ** 2
    m12 = Pt * om_t - Pth * om_th
    sh = -(om_t ** 2 - om_th ** 2)
    M0 = np.array([[m11 + sh, m12 - s], [m12 + s, m22 + sh]])   # M0 = Mtilde + s J - (om_t^2-om_th^2) I
    return dict(om_t=om_t, om_th=om_th, M0=M0, Uth=np.stack([Pth, om_th]), up=up)


def phi_gauge(d, th, nq=24):
    """phi(a, th) = phi_c(th) - int_a^c om_t dt  and  phi_c(th) = A sin(k0 th)/k0, A = q eps u'(c)."""
    a, c = A_, A_ + d
    up_c = seed(c)[1]
    phic = Q_ * EPS * up_c * np.sin(K0 * th) / K0
    xg, wg = np.polynomial.legendre.leggauss(nq)
    integ = np.zeros_like(th)
    for x, wq in zip(xg, wg):
        t = a + (x + 1) * d / 2
        integ += wq * d / 2 * bg(t, th)["om_t"]
    return phic, phic - integ


def rot(phi, V):
    c, s = np.cos(phi), np.sin(phi)
    return np.stack([c * V[..., 0, :] - s * V[..., 1, :], s * V[..., 0, :] + c * V[..., 1, :]], axis=-2)


class Reduced:
    def __init__(self, d, Mr, r, steps):
        self.d, self.Mr, self.r, self.steps = d, Mr, r, steps
        self.c = A_ + d
        self.th = PER * np.arange(Mr) / Mr
        j = np.rint(np.fft.fftfreq(Mr, d=1.0 / Mr))
        self.kap = 4 * j + r
        self.kap[np.abs(j) == Mr // 2] = 0.0     # drop the Nyquist mode
        self.nyq = np.abs(j) == Mr // 2
        self.h = d / steps
        self.coef = [bg(self.c - k * self.h / 2, self.th) for k in range(2 * steps + 1)]
        U = bg(self.c, self.th)["Uth"]
        nrm = np.hypot(U[0], U[1])
        self.n = np.stack([-U[1] / nrm, U[0] / nrm])
        self.min_norm_U = float(np.min(nrm))
        kh = self.kap
        self.S = {}
        for key, hh in (("half", self.h / 2), ("full", self.h)):
            cs = np.cos(kh * hh)
            with np.errstate(divide="ignore", invalid="ignore"):
                sk = np.where(kh != 0, np.sin(kh * hh) / np.where(kh != 0, kh, 1.0), hh)
            self.S[key] = (cs, sk, -kh * np.sin(kh * hh))

    def apply_S(self, key, Zh, Yh):
        cs, sk, ks = self.S[key]
        return cs * Zh + sk * Yh, ks * Zh + cs * Yh

    def forcing(self, idx, Zh, Yh):
        cf = self.coef[idx]
        Z = np.fft.ifft(Zh, axis=-1)
        Zth = np.fft.ifft(1j * self.kap * Zh, axis=-1)
        Y = np.fft.ifft(Yh, axis=-1)
        JY = np.stack([-Y[:, 1], Y[:, 0]], axis=1)
        JZth = np.stack([-Zth[:, 1], Zth[:, 0]], axis=1)
        M0Z = np.einsum("ijm,cjm->cim", cf["M0"], Z)
        f = 2 * cf["om_t"] * JY + 2 * cf["om_th"] * JZth - M0Z
        fh = np.fft.fft(f, axis=-1)
        fh[..., self.nyq] = 0
        return fh

    def solve(self, Y0):
        """Y0: (ncol, 2, Mr) physical values of Z_r(0) in the reduced (Bloch) representation. Returns Zh(d), Yh(d)."""
        Zh = np.zeros(Y0.shape, dtype=complex)
        Yh = np.fft.fft(Y0, axis=-1)
        Yh[..., self.nyq] = 0
        h = self.h
        for n in range(self.steps):
            i0, i1, i2 = 2 * n, 2 * n + 1, 2 * n + 2
            k1 = self.forcing(i0, Zh, Yh)
            Za, Ya = self.apply_S("half", Zh, Yh + h / 2 * k1)
            k2 = self.forcing(i1, Za, Ya)
            Zb, Yb = self.apply_S("half", Zh, Yh)
            Yb = Yb + h / 2 * k2
            k3 = self.forcing(i1, Zb, Yb)
            Zf, Yf = self.apply_S("full", Zh, Yh)
            Zs3, Ys3 = self.apply_S("half", 0 * Zh, k3)
            Zc, Yc = Zf + h * Zs3, Yf + h * Ys3
            k4 = self.forcing(i2, Zc, Yc)
            Z1, Y1 = self.apply_S("full", 0 * Zh, k1)
            Z23, Y23 = self.apply_S("half", 0 * Zh, k2 + k3)
            Zh = Zf + h / 6 * (Z1 + 2 * Z23)
            Yh = Yf + h / 6 * (Y1 + 2 * Y23 + k4)
        return Zh, Yh


def svd_class(d, N, Mr, steps, r, chunk=128):
    P = Reduced(d, Mr, r, steps)
    js = [j for j in range(-(N + 4) // 4 - 1, (N + 4) // 4 + 2) if abs(4 * j + r) <= N]
    q = np.maximum(1.0 / d, np.abs(P.kap))
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(P.kap != 0, np.sin(P.kap * d) / np.where(P.kap != 0, P.kap, 1.0), d)
    phic, phia = phi_gauge(d, P.th)
    ntil = rot(phic, P.n[None])[0]
    cols_true, cols_free, cols_gtrue, cols_gfree = [], [], [], []
    for s0 in range(0, len(js), chunk):
        jj = np.array(js[s0:s0 + chunk])
        gam = np.exp(1j * np.outer(4 * jj, P.th))                     # reduced representation of e^{i(4j+r)th}
        Y0 = gam[:, None, :] * P.n[None, :, :]
        Zh, _ = P.solve(Y0)
        Za = np.fft.ifft(Zh, axis=-1)
        Zg = rot(phia, Za)
        Y0h = np.fft.fft(Y0, axis=-1)
        Y0g = np.fft.fft(gam[:, None, :] * ntil[None, :, :], axis=-1)
        for store, arr in ((cols_true, Zh), (cols_free, sinc * Y0h), (cols_gtrue, np.fft.fft(Zg, axis=-1)),
                           (cols_gfree, sinc * Y0g)):
            store.append((q * arr / Mr).reshape(arr.shape[0], -1))
    K = {k: np.concatenate(v, axis=0).T for k, v in (("true", cols_true), ("free", cols_free),
                                                       ("gtrue", cols_gtrue), ("gfree", cols_gfree))}
    out = {}
    for k in ("true", "free", "gfree", "gtrue"):
        sv = np.linalg.svd(K[k], compute_uv=False)
        out["sigma_min_" + k] = float(sv[-1])
        out["sigma_max_" + k] = float(sv[0])
    U_, sv, Vh = np.linalg.svd(K["true"], full_matrices=False)
    v = Vh[-1].conj()
    thf = PER * np.arange(4096) / 4096
    gam_f = np.exp(1j * np.outer(thf, 4 * np.array(js))) @ v
    out["weak_dir_theta_peak"] = float(thf[int(np.argmax(np.abs(gam_f)))])
    out["weak_dir_x_peak_mod_2pi"] = float((K0 * thf[int(np.argmax(np.abs(gam_f)))]) % (2 * math.pi))
    kap_in = 4 * np.array(js) + r
    out["weak_dir_mean_abs_kappa"] = float(np.sum(np.abs(v) ** 2 * np.abs(kap_in)))
    out["weak_dir_mean_kappa_d_over_pi"] = out["weak_dir_mean_abs_kappa"] * d / math.pi
    out["weak_dir_peak_fraction"] = float(np.max(np.abs(gam_f)) ** 2 / np.mean(np.abs(gam_f) ** 2))
    out["corr_flat_opnorm"] = float(np.linalg.svd(K["true"] - K["free"], compute_uv=False)[0])
    out["corr_gauge_opnorm"] = float(np.linalg.svd(K["gtrue"] - K["gfree"], compute_uv=False)[0])
    out["n_columns"] = len(js)
    out["min_norm_U"] = P.min_norm_U
    tail = np.abs(np.concatenate([c.reshape(c.shape[0], 2, Mr) for c in cols_true], 0))
    out["output_tail_max"] = float(np.max(tail[..., np.abs(P.kap) > 0.8 * np.max(np.abs(P.kap))]))
    return out


def transported_angle(d, th):
    """Angle between R(phi_c) n at th - d and th + d with the exact spatial transport along t = c (sampled)."""
    c = A_ + d
    U1 = bg(c, th - d)["Uth"]
    U2 = bg(c, th + d)["Uth"]
    psi1, psi2 = np.arctan2(U1[1], U1[0]), np.arctan2(U2[1], U2[0])
    # exact spatial transport: int_{th-d}^{th+d} om_th(c, .) by Gauss-Legendre
    xg, wg = np.polynomial.legendre.leggauss(24)
    tr = np.zeros_like(th)
    for x, wq in zip(xg, wg):
        tr += wq * d * bg(c, th + x * d)["om_th"]
    ang = np.angle(np.exp(1j * (psi2 - psi1 + tr)))
    return ang


def probe(d, m_list, Mr_full, steps, theta_star, L_list=(0.01, 0.03, 0.1, 0.3)):
    """Bloch-periodized wave packets gamma = exp(i k th) g((th - th*)/L), k = round(pi m / d) (so k d ~ pi m),
    centred at th* (default: where |sin(transported angle / 2)| is smallest). gain = ||q(D)Z(a)|| / ||gamma||."""
    th_grid = PER * np.arange(1 << 16) / (1 << 16)
    ang = transported_angle(d, th_grid)
    if theta_star == "auto":
        i = int(np.argmin(np.abs(np.sin(ang / 2))))
        theta_star = float(th_grid[i])
    else:
        theta_star = float(theta_star)
    rows = []
    for m in m_list:
        k = int(round(math.pi * m / d))
        r = k % 4
        P = Reduced(d, Mr_full, r, steps)
        q = np.maximum(1.0 / d, np.abs(P.kap))
        with np.errstate(divide="ignore", invalid="ignore"):
            sinc = np.where(P.kap != 0, np.sin(P.kap * d) / np.where(P.kap != 0, P.kap, 1.0), d)
        for L in L_list:
            dth = np.angle(np.exp(1j * K0 * (P.th - theta_star))) / K0
            g = np.exp(-dth ** 2 / (2 * L * L))
            gam = np.exp(1j * (k - r) * P.th) * g
            Y0 = gam[None, None, :] * P.n[None, :, :]
            Zh, _ = P.solve(Y0)
            num = np.sqrt(np.sum(np.abs(q * Zh[0] / Mr_full) ** 2))
            den = np.sqrt(np.sum(np.abs(np.fft.fft(gam) / Mr_full) ** 2))
            free = np.sqrt(np.sum(np.abs(q * sinc * np.fft.fft(Y0[0], axis=-1) / Mr_full) ** 2))
            rows.append(dict(m=m, k=k, kd_over_pi=k * d / math.pi, L=L, gain=float(num / den),
                             flat_free_gain=float(free / den)))
    return dict(theta_star=theta_star, x_star=K0 * theta_star, transported_sin_half_at_star=float(np.abs(np.sin(
        np.interp(theta_star, th_grid, ang) / 2))), transported_angle_range=[float(ang.min()), float(ang.max())],
        rows=rows)


if __name__ == "__main__":
    t0 = time.time()
    mode = sys.argv[1]
    if mode == "svd":
        d, N, Mr, steps, cls = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        res = {f"class_{r}": svd_class(d, N, Mr, steps, int(r)) for r in cls}
        res = dict(d=d, N=N, Mr=Mr, steps=steps, classes=cls, **res,
                   sigma_min_true_over_classes=min(v["sigma_min_true"] for v in res.values()))
    elif mode == "probe":
        d, ms, Mr, steps, ts = float(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), \
            int(sys.argv[5]), sys.argv[6]
        res = dict(d=d, Mr=Mr, steps=steps, **probe(d, ms, Mr, steps, ts))
    else:
        raise SystemExit(__doc__)
    res["platform"] = platform.platform()
    res["wall_seconds"] = time.time() - t0
    print(json.dumps(res, indent=1))
