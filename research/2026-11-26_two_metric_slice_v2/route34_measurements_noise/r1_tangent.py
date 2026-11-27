"""Wave 2: linearized two-metric observation on route 1's background, sampled at many delays in one integration.

Background (evolved numerically with the perturbations): a = 2, P = 1/5 + eps cos th, Q = eps sin th, P_t = -1/4,
Q_t = 0 (winding 1, v* = 1/2). Perturbations: unit L^2 frame velocities f_P = e^{i(kappa+j) th} (dP_t) or
f_Q = e^{i(kappa+j) th} (e^P dQ_t), j in [-J, J]; the field is e^{i kappa th} u(th) with u on n points (kappa = 0 is the
direct full-grid calculation; kappa > 0 is a high-frequency window around the carrier). Gowdy equations and
dlambda_theta = -2t(dP_t P_th + P_t dP_th + 2 dP e^{2P} Q_t Q_th + e^{2P}(dQ_t Q_th + Q_t dQ_th)), dLambda the anchored mean.

Rows in route 1's norms (s = 0): OP = <k> dP(c)_k, OQ = <k> (e^{P(c)} dQ(c))_k, Rc = dlambda_theta(c)_k,
Ra = dlambda_theta(a)_k, Lc = dLambda(c). Configurations: O = (OP, OQ), A = O + Rc, D = A + Lc + Ra.
Integrators: scipy DOP853 restarted at every output time, or fixed-step GBS with outputs at macro-step boundaries.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp

CONFIGS = {"O": ("OP", "OQ"), "A": ("OP", "OQ", "Rc"), "D": ("OP", "OQ", "Rc", "Lc", "Ra")}


class R1Tangent:
    def __init__(self, eps, kappa, J, n, a=2.0, Ph=0.2, vstar=0.5, w=1):
        self.eps, self.kappa, self.J, self.n, self.a = float(eps), int(kappa), int(J), int(n), float(a)
        th = 2 * math.pi * np.arange(n) / n
        self.th = th
        kb = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
        self.kb = kb
        self.ikB = 1j * kb.astype(float)
        if n % 2 == 0:
            self.ikB[n // 2] = 0.0
        self.kU = kappa + kb
        self.ikU = 1j * self.kU.astype(float)
        if kappa == 0 and n % 2 == 0:
            self.ikU[n // 2] = 0.0
        self.mk2B = -(kb.astype(float) ** 2)
        self.mk2U = -(self.kU.astype(float) ** 2)
        if kappa == 0 and n % 2 == 0:
            self.mk2U[n // 2] = 0.0
        js = list(range(-J, J + 1))
        self.labels = [(c, kappa + j) for c in ("P", "Q") for j in js]
        m = len(self.labels)
        self.m = m
        P = Ph + eps * np.cos(w * th)
        Q = eps * np.sin(w * th)
        Pt = np.full(n, -vstar / a)
        Qt = np.zeros(n)
        self.B0 = np.stack([P, Pt, Q, Qt])
        U = np.zeros((4, m, n), dtype=complex)
        for i, (c, k) in enumerate(self.labels):
            env = np.exp(1j * (k - kappa) * th)          # envelope of e^{ik th}
            if c == "P":
                U[1, i] = env
            else:
                U[3, i] = np.exp(-P) * env
        self.U0 = U
        Pth = np.real(np.fft.ifft(self.ikB * np.fft.fft(P)))
        Qth = np.real(np.fft.ifft(self.ikB * np.fft.fft(Q)))
        fP, fQ = U[1], np.exp(P) * U[3]
        dlth_a = -2 * a * (fP * Pth + np.exp(P) * fQ * Qth)
        self.Ra = np.fft.fft(dlth_a, axis=-1) / n
        zero = np.nonzero(self.kU == 0)[0]
        self.zero = int(zero[0]) if len(zero) else None
        self.defect = self.Ra[:, self.zero] if self.zero is not None else None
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
        if self.kappa == 0:
            dl = -t * np.mean(2 * Pt * pt + 2 * Pth * pth + 2 * E * p * (Qt * Qt + Qth * Qth)
                              + 2 * E * (Qt * qt + Qth * qth), axis=-1)
        else:
            dl = np.zeros(m, dtype=complex)
        return np.concatenate([dB.astype(complex).ravel(), dU.ravel(), dl])

    def observe(self, c, y):
        n, m = self.n, self.m
        B = y[:4 * n].real.reshape(4, n)
        U = y[4 * n:4 * n + 4 * m * n].reshape(4, m, n)
        dLam = y[4 * n + 4 * m * n:]
        P, Pt, Q, Qt = B
        SB = np.fft.fft(np.stack([P, Q]), axis=-1)
        Pth, Qth = np.real(np.fft.ifft(self.ikB * SB, axis=-1))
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
        blocks = []
        for ch in CONFIGS[cf]:
            if ch == "Lc":
                if self.kappa == 0:
                    blocks.append(rows["Lc"].T)
            else:
                blocks.append(rows[ch].T)
        return np.concatenate(blocks, axis=0)

    def null_basis(self):
        if self.defect is None or np.linalg.norm(self.defect) < 1e-300:
            return None                      # eps = 0: U_theta(a) = 0, the constraint is vacuous
        cvec = np.conj(self.defect)
        Qm, _ = np.linalg.qr(np.concatenate([cvec[:, None] / np.linalg.norm(cvec), np.eye(self.m)], axis=1))
        return Qm[:, 1:self.m]

    def integrate(self, times, method="DOP853", rtol=1e-12, atol=1e-14, H=None, levels=8, callback=None):
        """Yield (c, y(c)) for increasing output times."""
        t, y = self.a, self.y0.copy()
        if method == "DOP853":
            for c in times:
                if c > t:
                    sol = solve_ivp(self.rhs, (t, c), y, method="DOP853", rtol=rtol, atol=atol, t_eval=[c])
                    assert sol.success, sol.message
                    y = sol.y[:, -1]
                    t = c
                yield c, y
        else:
            steps_done = 0
            targets = list(times)
            idx = 0
            while idx < len(targets):
                c = targets[idx]
                while t < c - 1e-12:
                    y = gbs_step(self.rhs, t, y, H, levels)
                    steps_done += 1
                    t = self.a + steps_done * H
                yield c, y
                idx += 1


def gbs_step(f, t, y, H, levels=8):
    nseq = [2 * (j + 1) for j in range(levels)]
    f0 = f(t, y)
    T = []
    for j, nj in enumerate(nseq):
        h = H / nj
        z0, z1 = y, y + h * f0
        for mm in range(1, nj):
            z0, z1 = z1, z0 + 2 * h * f(t + mm * h, z1)
        row = [0.5 * (z0 + z1 + h * f(t + H, z1))]
        for q in range(1, j + 1):
            ratio = (nj / nseq[j - q]) ** 2
            row.append(row[q - 1] + (row[q - 1] - T[q - 1]) / (ratio - 1))
        T = row
    return T[-1]


def gains(prob, rows, cf, constrained, want_vector=False, count=3):
    A = prob.matrix(rows, cf)
    N = prob.null_basis() if constrained else None
    M = A @ N if N is not None else A
    if want_vector:
        _, s, Vh = np.linalg.svd(M, full_matrices=False)
        v = Vh[-1].conj()
        x = N @ v if N is not None else v
        return s[-count:][::-1], x
    s = np.linalg.svd(M, compute_uv=False)
    return s[-count:][::-1], None
