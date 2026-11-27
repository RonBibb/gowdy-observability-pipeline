"""Principal (high-frequency) structure of the two-full-metric map, from transports only.

Frame (e_P, e_Q = e^{-P} d_Q), connection D e_P = omega e_Q, D e_Q = -omega e_P, omega = e^P dQ.
Parallel transport rotates frame components by -int omega.  A_+ transports from (a, th-d) to (c, th)
along th - t = const, A_- from (a, th+d) along th + t = const.

With F(th) = f(th+d) (velocity, initial frame at (a, th+d)), TF(th) = F(th-2d), W = A_-^{-1}A_+,
U = W T, the principal readings in the weights of linearized_observation.py are
    orbit   : (1/2)(I - U) F                       (2-vector, L^2)
    R_c     : -(1/2)[ (I+U)F . B + (I-U)F . B_t ]   B = A_-^{-1}U_th(c), B_t = A_-^{-1}U_t(c)
    R_a     : -F . B_a                              B_a(th) = U_th(a, th+d)   (exact)
A carrier e^{i kappa th} multiplies U by e^{-2 i kappa d}.
"""
import math

import numpy as np

from ernst_background import Ernst


def rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)


def ray_angles(bg, delay, theta, nodes=48):
    """alpha_pm(theta) = -int_{gamma_pm} omega, Gauss-Legendre in time."""
    a, c = bg.a, bg.a + delay
    x, w = np.polynomial.legendre.leggauss(nodes)
    s = a + (x + 1) * delay / 2
    wt = w * delay / 2
    alpha_p = np.zeros_like(theta)
    alpha_m = np.zeros_like(theta)
    for si, wi in zip(s, wt):
        Fp = bg.fields(si, theta - (c - si))   # + ray: th(s) = th - (c - s)
        Fm = bg.fields(si, theta + (c - si))   # - ray: th(s) = th + (c - s)
        eP_p, eP_m = np.exp(Fp["P"]), np.exp(Fm["P"])
        alpha_p -= wi * eP_p * (Fp["Qt"] + Fp["Qth"])
        alpha_m -= wi * eP_m * (Fm["Qt"] - Fm["Qth"])
    return alpha_p, alpha_m


def principal_fields(bg, delay, theta, nodes=48):
    a, c = bg.a, bg.a + delay
    alpha_p, alpha_m = ray_angles(bg, delay, theta, nodes)
    Fc = bg.fields(c, theta)
    eP = np.exp(Fc["P"])
    Uth_c = np.stack([Fc["Pth"], eP * Fc["Qth"]], axis=-1)
    Ut_c = np.stack([Fc["Pt"], eP * Fc["Qt"]], axis=-1)
    back = rot(-alpha_m)
    B = np.einsum("...ij,...j->...i", back, Uth_c)
    Bt = np.einsum("...ij,...j->...i", back, Ut_c)
    Fa = bg.fields(a, theta + delay)
    Ba = np.stack([Fa["Pth"], np.exp(Fa["P"]) * Fa["Qth"]], axis=-1)
    W = rot(alpha_p - alpha_m)
    return dict(alpha_p=alpha_p, alpha_m=alpha_m, B=B, Bt=Bt, Ba=Ba, W=W,
                rho=(alpha_m - alpha_p) / 2)


def periodic_shift(values, theta_period, shift):
    """values sampled on an equispaced grid of [0, period); return values(th - shift) spectrally."""
    n = values.shape[0]
    k = np.fft.fftfreq(n, theta_period / (2 * np.pi * n))  # physical wavenumbers (multiples of 2pi/period)
    h = np.fft.fft(values, axis=0)
    phase = np.exp(-1j * k * shift)
    shaped = phase.reshape((n,) + (1,) * (values.ndim - 1))
    out = np.fft.ifft(h * shaped, axis=0)
    return out.real if np.isrealobj(values) else out


def gramian(bg, delay, n_theta=2 ** 16, J_max=4, nodes=48):
    """lambda_min of G_J over the whole circle for J = 0..J_max, both rows and each alone.

    All fields have period 2pi/k0, so the circle is sampled on [0, 2pi/k0) with n_theta points
    and shifts by 2d are done spectrally (exact for band-limited smooth data).
    """
    period = 2 * np.pi / bg.k0
    theta = period * np.arange(n_theta) / n_theta
    pf = principal_fields(bg, delay, theta, nodes)
    W, B, Ba = pf["W"], pf["B"], pf["Ba"]
    results = {}
    for rows_name, rows in (("both_rows", (B, Ba)), ("terminal_row", (B,)), ("initial_row", (Ba,))):
        G = np.zeros((n_theta, 2, 2))
        current = [r.copy() for r in rows]
        per_J = []
        for J in range(J_max + 1):
            for r in current:
                G += r[:, :, None] * r[:, None, :]
            lam = np.linalg.eigvalsh(G)[:, 0]
            dlam = np.max(np.abs(np.diff(np.concatenate([lam, lam[:1]])))) / (period / n_theta)
            per_J.append({"J": J, "min_lambda": float(lam.min()),
                          "argmin_theta": float(theta[np.argmin(lam)]),
                          "max_lambda_min": float(lam.max()),
                          "lipschitz_estimate": float(dlam),
                          "certified_lower": float(lam.min() - 0.5 * (period / n_theta) * dlam)})
            # advance: r_{J+1}(th) = W(th) r_J(th - 2d)
            current = [np.einsum("tij,tj->ti", W, periodic_shift(r, period, 2 * delay)) for r in current]
        results[rows_name] = per_J
    scale = float(np.max(np.sum(B ** 2, axis=-1)))
    return {"n_theta_per_period": n_theta, "max_B_squared": scale,
            "max_Ba_squared": float(np.max(np.sum(Ba ** 2, axis=-1))),
            "max_abs_rho": float(np.max(np.abs(pf["rho"]))), "rows": results}


class PrincipalOperator:
    """Matrix of the principal map on envelopes G with relative modes k0*j, |j| <= J."""

    def __init__(self, bg, delay, J, n_grid=None, nodes=48):
        self.bg, self.delay, self.J = bg, delay, J
        self.k0 = bg.k0
        n = n_grid or max(64, 4 * (J + 24))
        self.n = n
        period = 2 * np.pi / bg.k0
        self.theta = period * np.arange(n) / n
        pf = principal_fields(bg, delay, self.theta, nodes)
        self.W, self.B, self.Bt, self.Ba = pf["W"], pf["B"], pf["Bt"], pf["Ba"]
        self.m = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
        self.js = np.arange(-J, J + 1)
        # columns: unit envelopes e^{i k0 j th} e_X
        cols = []
        for X in (0, 1):
            for j in self.js:
                G = np.zeros((n, 2), dtype=complex)
                G[:, X] = np.exp(1j * self.k0 * j * self.theta)
                cols.append(G)
        self.G = np.stack(cols)  # (ncol, n, 2)
        self.TG = np.stack([np.fft.ifft(np.fft.fft(G, axis=0) *
                                         np.exp(-2j * self.k0 * self.m * delay)[:, None], axis=0)
                            for G in self.G])
        self.WTG = np.einsum("tij,ctj->cti", self.W, self.TG)

    def matrix(self, phi, channels=("orbit", "Rc", "Ra")):
        z = np.exp(1j * phi)
        UG = z * self.WTG
        blocks = []
        n = self.n
        if "orbit" in channels:
            orb = 0.5 * (self.G - UG)
            blocks += [np.fft.fft(orb[:, :, 0], axis=1) / n, np.fft.fft(orb[:, :, 1], axis=1) / n]
        if "Rc" in channels:
            rc = -0.5 * (np.einsum("cti,ti->ct", self.G + UG, self.B)
                         + np.einsum("cti,ti->ct", self.G - UG, self.Bt))
            blocks.append(np.fft.fft(rc, axis=1) / n)
        if "Ra" in channels:
            ra = -np.einsum("cti,ti->ct", self.G, self.Ba)
            blocks.append(np.fft.fft(ra, axis=1) / n)
        return np.concatenate(blocks, axis=1).T

    def smallest(self, phi, channels=("orbit", "Rc", "Ra"), count=1):
        s = np.linalg.svd(self.matrix(phi, channels), compute_uv=False)
        return s[-count:][::-1] if count > 1 else float(s[-1])
