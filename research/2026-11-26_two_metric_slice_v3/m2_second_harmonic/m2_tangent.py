"""Route M2 (v3): linearized two-metric observation on the two-harmonic background.

A copy of route 3-4's `r1_tangent.R1Tangent` (v2, wave 2/4) with one change: the background at t = a = 2 is
    P = 1/5 + eps cos th + eta cos 2th,  Q = eps sin th + eta sin 2th,  P_t = -1/4,  Q_t = 0   (v* = 1/2).
With eta = 0 every array is bit-identical to R1Tangent(eps, 0, J, n) (eta * cos 2th adds +0.0).
The background is evolved numerically together with the tangent columns; nothing else is changed:
unit L^2 frame velocities f_P = e^{ik th} (dP_t) or f_Q = e^{ik th} (e^P dQ_t), |k| <= J, full grid (kappa = 0);
rows in route 1's norms (s = 0): OP = <k> dP(c)_k, OQ = <k> (e^{P(c)} dQ(c))_k, Rc = dlambda_theta(c)_k,
Ra = dlambda_theta(a)_k, Lc = dLambda(c) (anchored mean). Configurations: A = (OP, OQ, Rc), D = A + Lc + Ra.
The admissible subspace is the momentum constraint: the k = 0 coefficient of dlambda_theta(a) vanishes.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp

CONFIGS = {"O": ("OP", "OQ"), "A": ("OP", "OQ", "Rc"), "D": ("OP", "OQ", "Rc", "Lc", "Ra")}


class M2Tangent:
    def __init__(self, eps, eta, J, n, a=2.0, Ph=0.2, vstar=0.5):
        self.eps, self.eta, self.J, self.n, self.a = float(eps), float(eta), int(J), int(n), float(a)
        self.kappa = 0
        th = 2 * math.pi * np.arange(n) / n
        self.th = th
        kb = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
        self.kb = kb
        self.ikB = 1j * kb.astype(float)
        if n % 2 == 0:
            self.ikB[n // 2] = 0.0
        self.kU = kb
        self.ikU = 1j * self.kU.astype(float)
        if n % 2 == 0:
            self.ikU[n // 2] = 0.0
        self.mk2B = -(kb.astype(float) ** 2)
        self.mk2U = -(self.kU.astype(float) ** 2)
        if n % 2 == 0:
            self.mk2U[n // 2] = 0.0
        js = list(range(-J, J + 1))
        self.labels = [(c, j) for c in ("P", "Q") for j in js]
        m = len(self.labels)
        self.m = m
        P = Ph + eps * np.cos(th) + eta * np.cos(2 * th)
        Q = eps * np.sin(th) + eta * np.sin(2 * th)
        Pt = np.full(n, -vstar / a)
        Qt = np.zeros(n)
        self.B0 = np.stack([P, Pt, Q, Qt])
        U = np.zeros((4, m, n), dtype=complex)
        for i, (c, k) in enumerate(self.labels):
            env = np.exp(1j * k * th)
            if c == "P":
                U[1, i] = env
            else:
                U[3, i] = np.exp(-P) * env
        self.U0 = U
        Pth = np.real(np.fft.ifft(self.ikB * np.fft.fft(P)))
        Qth = np.real(np.fft.ifft(self.ikB * np.fft.fft(Q)))
        self.Pth_a, self.Qth_a = Pth, Qth
        fP, fQ = U[1], np.exp(P) * U[3]
        dlth_a = -2 * a * (fP * Pth + np.exp(P) * fQ * Qth)
        self.Ra = np.fft.fft(dlth_a, axis=-1) / n
        zero = np.nonzero(self.kU == 0)[0]
        self.zero = int(zero[0])
        self.defect = self.Ra[:, self.zero]
        # background momentum constraint at a: mean of lambda_theta(a) = -2a mean(P_t P_th + e^{2P} Q_t Q_th)
        self.momentum_mean_a = float(np.mean(-2 * a * (Pt * Pth + np.exp(2 * P) * Qt * Qth)))
        self.y0 = np.concatenate([self.B0.astype(complex).ravel(), U.ravel(), np.zeros(m, dtype=complex)])
        self.nfev = 0

    def rhs(self, t, y):
        self.nfev += 1
        n, m = self.n, self.m
        B = y[:4 * n].real.reshape(4, n)
        U = y[4 * n:4 * n + 4 * m * n].reshape(4, m, n)
        P, Pt, Q, Qt = B
        SB = np.fft.fft(np.stack([P, Q]), axis=-1)
        Pth, Qth = np.real(np.fft.ifft(self.ikB * SB, axis=-1))
        Pxx, Qxx = np.real(np.fft.ifft(self.mk2B * SB, axis=-1))
        E = np.exp(2 * P)
        dB = np.stack([Pt, -Pt / t + Pxx + E * (Qt * Qt - Qth * Qth), Qt, -Qt / t + Qxx - 2 * (Pt * Qt - Pth * Qth)])
        p, pt, q, qt = U
        Sp, Sq = np.fft.fft(p, axis=-1), np.fft.fft(q, axis=-1)
        pth, qth = np.fft.ifft(self.ikU * Sp, axis=-1), np.fft.ifft(self.ikU * Sq, axis=-1)
        pxx, qxx = np.fft.ifft(self.mk2U * Sp, axis=-1), np.fft.ifft(self.mk2U * Sq, axis=-1)
        ptt = -pt / t + pxx + 2 * E * p * (Qt * Qt - Qth * Qth) + 2 * E * (Qt * qt - Qth * qth)
        qtt = -qt / t + qxx - 2 * (pt * Qt + Pt * qt - pth * Qth - Pth * qth)
        dU = np.stack([pt, ptt, qt, qtt])
        dl = -t * np.mean(2 * Pt * pt + 2 * Pth * pth + 2 * E * p * (Qt * Qt + Qth * Qth)
                          + 2 * E * (Qt * qt + Qth * qth), axis=-1)
        return np.concatenate([dB.astype(complex).ravel(), dU.ravel(), dl])

    def background(self, c, y):
        n = self.n
        P, Pt, Q, Qt = y[:4 * n].real.reshape(4, n)
        SB = np.fft.fft(np.stack([P, Q]), axis=-1)
        Pth, Qth = np.real(np.fft.ifft(self.ikB * SB, axis=-1))
        return P, Pt, Q, Qt, Pth, Qth

    def observe(self, c, y):
        n, m = self.n, self.m
        U = y[4 * n:4 * n + 4 * m * n].reshape(4, m, n)
        dLam = y[4 * n + 4 * m * n:]
        P, Pt, Q, Qt, Pth, Qth = self.background(c, y)
        E = np.exp(2 * P)
        p, pt, q, qt = U
        pth = np.fft.ifft(self.ikU * np.fft.fft(p, axis=-1), axis=-1)
        qth = np.fft.ifft(self.ikU * np.fft.fft(q, axis=-1), axis=-1)
        dlth = -2 * c * (pt * Pth + Pt * pth + 2 * p * E * Qt * Qth + E * (qt * Qth + Qt * qth))
        wk = np.sqrt(1.0 + self.kU.astype(float) ** 2)
        co = lambda x: np.fft.fft(x, axis=-1) / n
        rows = {"OP": wk * co(p), "OQ": wk * co(np.exp(P) * q), "Rc": co(dlth), "Ra": self.Ra, "Lc": dLam[:, None]}
        top = np.argsort(-np.abs(self.kb))[:4]
        tail = float(max(np.max(np.abs(rows[ch][:, top])) for ch in ("OP", "OQ", "Rc")))
        return rows, tail

    def matrix(self, rows, cf):
        return np.concatenate([rows[ch].T for ch in CONFIGS[cf]], axis=0)

    def null_basis(self):
        if np.linalg.norm(self.defect) < 1e-300:
            return None
        cvec = np.conj(self.defect)
        Qm, _ = np.linalg.qr(np.concatenate([cvec[:, None] / np.linalg.norm(cvec), np.eye(self.m)], axis=1))
        return Qm[:, 1:self.m]

    def integrate(self, times, rtol=1e-12, atol=1e-14):
        """Yield (c, y(c)) for increasing output times (DOP853 restarted at each output, no step storage)."""
        t, y = self.a, self.y0.copy()
        for c in times:
            if c > t:
                sol = solve_ivp(self.rhs, (t, c), y, method="DOP853", rtol=rtol, atol=atol, t_eval=[c])
                assert sol.success, sol.message
                y = sol.y[:, -1]
                t = c
            yield c, y


def gains(prob, rows, cf, count=3):
    """Smallest singular values on the admissible subspace and the weakest admissible direction (full basis)."""
    A = prob.matrix(rows, cf)
    N = prob.null_basis()
    M = A @ N if N is not None else A
    _, s, Vh = np.linalg.svd(M, full_matrices=False)
    v = Vh[-1].conj()
    x = N @ v if N is not None else v
    return s[-count:][::-1], x, A
