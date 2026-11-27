"""Route 6A discriminator (numerically observed only): kappa_D, inf spec H, kappa_fe (fitted positive u), and the bottom of the
exact homogeneous-reference test operator T_h, at one delay, in the eps -> 0 geometry and in the eps = 3e-4 geometry.

Geometry (DERIVATION_free_envelope.md section 1):
  terminal tangent V(x) at c = 2 + d in the frame (dP, e^P dQ); eps -> 0: V0 = (-p1(c) sin x, e^{P_h(c)} cos d cos x);
  eps > 0: (P_th, e^P Q_th)(c) from a pseudo-spectral solution of the full Gowdy equations (divided by eps).
  initial tangent nu(th) = (-sin th, e^{1/5 + eps cos th} cos th)/norm.
  n(x) = rot90(V(x))/|V(x)|; a_+(th) = <n(th+d), nu(th)>, a_-(th) = <n(th-d), nu(th)>.
Free envelope: F(gamma) = (1/4) <gamma, H gamma>, H = w + b(.+d) S + S* b(.+d), (S gamma)(psi) = gamma(psi + 2d),
  w(psi) = 2 + <n(psi), nu(psi-d)>^2 + <n(psi), nu(psi+d)>^2, b(th) = a_+ a_- - <n(th+d), n(th-d)>.
T_h(gamma) = (q(D) S_1(D) g1, q(D) S_fl(D) g2, nu_1 C_1(D) g1 + nu_2 C_fl(D) g2), g = gamma n.

Usage: python -B discriminator.py d eps out.json      (eps = 0 for the eps -> 0 geometry)
"""
import json
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.optimize as so
import scipy.special as sp
from scipy.integrate import solve_ivp

A0 = 2.0
PH0 = 0.2


def p1_coef():
    M = np.array([[sp.j0(2.0), sp.y0(2.0)], [sp.j1(2.0), sp.y1(2.0)]])
    return np.linalg.solve(M, np.array([1.0, 0.0]))


AL, BE = p1_coef()


def p1(t):
    return AL * sp.j0(t) + BE * sp.y0(t)


def gowdy_terminal(eps, cs, n=64):
    """Fourier coefficients of (P_th, e^P Q_th)/eps at each t in cs (full nonlinear Gowdy equations, areal time)."""
    th = 2 * np.pi * np.arange(n) / n
    k = np.fft.fftfreq(n, 1.0 / n)
    ik = 1j * k
    k2 = k ** 2

    def dth(f):
        return np.real(np.fft.ifft(ik * np.fft.fft(f)))

    def dthth(f):
        return np.real(np.fft.ifft(-k2 * np.fft.fft(f)))

    def rhs(t, y):
        P, Q, Pt, Qt = y[:n], y[n:2 * n], y[2 * n:3 * n], y[3 * n:]
        Pth, Qth = dth(P), dth(Q)
        Ptt = -Pt / t + dthth(P) + np.exp(2 * P) * (Qt ** 2 - Qth ** 2)
        Qtt = -Qt / t + dthth(Q) - 2 * (Pt * Qt - Pth * Qth)
        return np.concatenate([Pt, Qt, Ptt, Qtt])

    y0 = np.concatenate([PH0 + eps * np.cos(th), eps * np.sin(th), -0.25 * np.ones(n), np.zeros(n)])
    sol = solve_ivp(rhs, (A0, max(cs)), y0, method="DOP853", rtol=1e-12, atol=1e-15, t_eval=sorted(cs))
    out = {}
    for j, t in enumerate(sol.t):
        P, Q = sol.y[:n, j], sol.y[n:2 * n, j]
        V1 = dth(P) / eps
        V2 = np.exp(P) * dth(Q) / eps
        out[float(t)] = (np.fft.fft(V1) / n, np.fft.fft(V2) / n, k)
    return out


class Geometry:
    def __init__(self, d, eps, coef=None):
        self.d, self.eps = d, eps
        self.c = A0 + d
        self.A = p1(self.c)
        self.B = np.exp(PH0 - 0.5 * np.log(self.c / 2)) * np.cos(d)
        self.coef = coef

    def V(self, x):
        if self.eps == 0:
            return -self.A * np.sin(x), self.B * np.cos(x)
        c1, c2, k = self.coef
        E = np.exp(1j * np.outer(x, k))
        return np.real(E @ c1), np.real(E @ c2)

    def n(self, x):
        v1, v2 = self.V(x)
        r = np.hypot(v1, v2)
        return -v2 / r, v1 / r

    def nu(self, th):
        v1, v2 = -np.sin(th), np.exp(PH0 + self.eps * np.cos(th)) * np.cos(th)
        r = np.hypot(v1, v2)
        return v1 / r, v2 / r

    def apm(self, th):
        n1p, n2p = self.n(th + self.d)
        n1m, n2m = self.n(th - self.d)
        v1, v2 = self.nu(th)
        return n1p * v1 + n2p * v2, n1m * v1 + n2m * v2, n1p * n1m + n2p * n2m

    def w(self, psi):
        n1, n2 = self.n(psi)
        a1, a2 = self.nu(psi - self.d)
        b1, b2 = self.nu(psi + self.d)
        return 2 + (n1 * a1 + n2 * a2) ** 2 + (n1 * b1 + n2 * b2) ** 2

    def b(self, th):
        ap, am, nn = self.apm(th)
        return ap * am - nn


def kappa_D(G, M=2 ** 16):
    th = 2 * np.pi * np.arange(M) / M
    ap, am, _ = G.apm(th)
    mu = ap ** 2 + am ** 2
    j = int(np.argmin(mu))
    res = so.minimize_scalar(lambda t: float(sum(x ** 2 for x in G.apm(np.array([t]))[:2])[0]),
                             bounds=(th[j] - 2 * np.pi / M, th[j] + 2 * np.pi / M), method="bounded",
                             options=dict(xatol=1e-14))
    mmin = min(float(mu[j]), float(res.fun))
    return float(np.sqrt(mmin / 2)), float(res.x)


def toeplitz_from(f_grid, N):
    M = f_grid.size
    fh = np.fft.fft(f_grid) / M
    idx = np.arange(-2 * N, 2 * N + 1)
    col = fh[np.arange(0, 2 * N + 1) % M]                  # f_{j-k}, j-k = 0..2N
    row = fh[(-np.arange(0, 2 * N + 1)) % M]               # f_{j-k}, j-k = 0..-2N
    del idx
    return sla.toeplitz(col, row)


def H_bottom(G, N, M=None, absb=False):
    """Bottom eigenvalue of the compression of H (or H~ with |b|) to Fourier modes |k| <= N."""
    M = M or max(8 * N, 4096)
    psi = 2 * np.pi * np.arange(M) / M
    wv = G.w(psi)
    bv = G.b(psi + G.d)
    if absb:
        bv = np.abs(bv)
    Tw = toeplitz_from(wv, N)
    Tb = toeplitz_from(bv, N)
    ks = np.arange(-N, N + 1)
    ph = np.exp(2j * ks * G.d)
    Hm = Tw + Tb * ph[None, :] + np.conj(ph)[:, None] * Tb
    Hm = (Hm + Hm.conj().T) / 2
    vals, vecs = sla.eigh(Hm, subset_by_index=[0, 1])
    return float(vals[0]), float(vals[1]), vecs[:, 0], ks


def orbit_bottom(G, L=100000, psi0=0.3, absb=True):
    n = np.arange(L)
    psi = psi0 + 2 * G.d * n
    dg = G.w(psi)
    off = G.b(psi[:-1] + G.d)
    if absb:
        off = -np.abs(off)
    v = sla.eigh_tridiagonal(dg, off, select="i", select_range=(0, 0), eigvals_only=True)
    return float(v[0])


def S1C1(k, a, c):
    """Bessel-0 component: S_1k = -w_k(c) (w(a)=0, w'(a)=1), C_1k = y_k(c) (y(a)=1, y'(a)=0)."""
    k = np.abs(np.asarray(k, dtype=float))
    S = np.empty_like(k)
    C = np.empty_like(k)
    z = k == 0
    S[z] = -np.sqrt(a * c) * np.log(c / a)
    C[z] = np.sqrt(c / a) * (1 - np.log(c / a) / 2)
    kk = k[~z]
    ka, kc = kk * a, kk * c
    W = 2 / np.pi
    z1a, z2a = np.sqrt(a) * sp.j0(ka), np.sqrt(a) * sp.y0(ka)
    z1c, z2c = np.sqrt(c) * sp.j0(kc), np.sqrt(c) * sp.y0(kc)
    z1pa = sp.j0(ka) / (2 * np.sqrt(a)) - kk * np.sqrt(a) * sp.j1(ka)
    z2pa = sp.y0(ka) / (2 * np.sqrt(a)) - kk * np.sqrt(a) * sp.y1(ka)
    S[~z] = -(z1a * z2c - z2a * z1c) / W
    C[~z] = (z2pa * z1c - z1pa * z2c) / W
    return S, C


def Th_bottom(G, N, M=None, flat=False):
    """Smallest singular value of T_h (or T_fl) restricted to gamma in span{e^{ik th}: |k| <= N}; L2 norms by M-point quadrature."""
    M = M or 8 * N
    th = 2 * np.pi * np.arange(M) / M
    ks = np.arange(-N, N + 1)
    kf = np.fft.fftfreq(M, 1.0 / M)
    d, a, c = G.d, A0, G.c
    q = np.maximum(1 / d, np.abs(kf))
    Sfl = np.where(kf == 0, -d, -np.sin(kf * d) / np.where(kf == 0, 1, kf))
    Cfl = np.cos(kf * d)
    if flat:
        S1, C1 = Sfl, Cfl
    else:
        S1, C1 = S1C1(kf, a, c)
    n1, n2 = G.n(th)
    v1, v2 = G.nu(th)
    E = np.exp(1j * np.outer(th, ks)) / np.sqrt(2 * np.pi)
    g1h = np.fft.fft(n1[:, None] * E, axis=0)
    g2h = np.fft.fft(n2[:, None] * E, axis=0)
    del E
    wq = np.sqrt(2 * np.pi / M)
    Gm = np.zeros((ks.size, ks.size), dtype=complex)
    for blk in (np.fft.ifft((q * S1)[:, None] * g1h, axis=0), np.fft.ifft((q * Sfl)[:, None] * g2h, axis=0),
                v1[:, None] * np.fft.ifft(C1[:, None] * g1h, axis=0) + v2[:, None] * np.fft.ifft(Cfl[:, None] * g2h, axis=0)):
        blk = blk * wq
        Gm += blk.conj().T @ blk
    Gm = (Gm + Gm.conj().T) / 2
    vals = sla.eigh(Gm, eigvals_only=True, subset_by_index=[0, 0])
    return float(np.sqrt(max(vals[0], 0.0)))


def test_fn_value(G, logu_coef, M=2 ** 15):
    """inf over a psi grid of w(psi) - |b(psi+d)| u(psi+2d)/u(psi) - |b(psi-d)| u(psi-2d)/u(psi), log u = sum c_j cos(2 j psi)."""
    psi = 2 * np.pi * np.arange(M) / M
    j = np.arange(1, len(logu_coef) + 1)

    def lu(x):
        return np.cos(2 * np.outer(x, j)) @ logu_coef

    l0 = lu(psi)
    R = G.w(psi) - np.abs(G.b(psi + G.d)) * np.exp(lu(psi + 2 * G.d) - l0) - np.abs(G.b(psi - G.d)) * np.exp(lu(psi - 2 * G.d) - l0)
    return R


def fit_u(G, vec, ks, J=24, M=4096):
    """Initial log u from the H~ ground state (|phi| on a grid, cosine projection where phi is not tiny), then maximize the
    soft-min of the test-function expression over the J cosine coefficients (analytic gradient)."""
    psi = 2 * np.pi * np.arange(M) / M
    phi = np.exp(1j * np.outer(psi, ks)) @ vec
    jmax = int(np.argmax(np.abs(phi)))
    phi = np.real(phi * np.conj(phi[jmax]) / np.abs(phi[jmax]))
    amp = np.abs(phi)
    lg = np.log(np.maximum(amp, amp.max() * 1e-12))
    jj = np.arange(1, J + 1)
    Cm = np.cos(2 * np.outer(psi, jj))
    c0, *_ = np.linalg.lstsq(Cm, lg - lg.mean(), rcond=None)
    Mf = 2 ** 14
    pf = 2 * np.pi * np.arange(Mf) / Mf
    wv = G.w(pf)
    bp = np.abs(G.b(pf + G.d))
    bm = np.abs(G.b(pf - G.d))
    C0 = np.cos(2 * np.outer(pf, jj))
    Dp = np.cos(2 * np.outer(pf + 2 * G.d, jj)) - C0
    Dm = np.cos(2 * np.outer(pf - 2 * G.d, jj)) - C0

    def R_of(c):
        ep, em_ = np.exp(Dp @ c), np.exp(Dm @ c)
        return wv - bp * ep - bm * em_, ep, em_

    def score(c, beta):
        R, ep, em_ = R_of(c)
        m = R.min()
        wts = np.exp(-beta * (R - m))
        Z = wts.mean()
        val = m - np.log(Z) / beta
        p = wts / wts.sum()
        dR = -(bp * ep)[:, None] * Dp - (bm * em_)[:, None] * Dm
        grad = p @ dR
        return -val, -grad

    best = c0
    for beta in (30.0, 100.0, 300.0, 1000.0, 3000.0):
        r = so.minimize(score, best, args=(beta,), jac=True, method="L-BFGS-B", options=dict(maxiter=500))
        best = r.x
    R = test_fn_value(G, best, M=2 ** 16)
    R0 = test_fn_value(G, c0, M=2 ** 16)
    return best, float(R.min()), float(R0.min())


def main():
    d, eps, outp = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    t0 = time.time()
    coef = None
    if eps > 0:
        coef = gowdy_terminal(eps, [A0 + d])[float(A0 + d)]
    G = Geometry(d, eps, coef)
    out = dict(d=d, eps=eps, A=float(G.A), B=float(G.B))
    kD, th_star = kappa_D(G)
    out.update(kappa_D=kD, kappa_D_theta=th_star)
    print(json.dumps(dict(d=d, eps=eps, kappa_D=kD, theta=th_star)), file=sys.stderr, flush=True)
    Hres = {}
    for N in (128, 256, 512, 1024):
        l0, l1, vec, ks = H_bottom(G, N, absb=True)
        ls, _, _, _ = H_bottom(G, N, absb=False)
        Hres[N] = dict(Htilde_bottom=l0, Htilde_second=l1, H_bottom=ls)
        print(json.dumps(dict(d=d, eps=eps, N=N, **Hres[N], sec=round(time.time() - t0, 1))), file=sys.stderr, flush=True)
        vecN, ksN = vec, ks
    out["H_fourier"] = {str(k): v for k, v in Hres.items()}
    out["H_orbit_sections"] = {str(L): orbit_bottom(G, L=L) for L in (20000, 100000)}
    lam = min(Hres[1024]["Htilde_bottom"], Hres[1024]["H_bottom"])
    out["kappa_H"] = float(0.5 * np.sqrt(max(lam, 0)))
    c, Rmin, R0min = fit_u(G, vecN, ksN)
    out.update(kappa_fe=float(0.5 * np.sqrt(max(Rmin, 0))), kappa_fe_initial_fit=float(0.5 * np.sqrt(max(R0min, 0))),
               test_fn_inf=Rmin, logu_coef=[float(x) for x in c])
    Th = {}
    for N in (128, 256, 512):
        Th[N] = dict(T_h=Th_bottom(G, N), T_fl=Th_bottom(G, N, flat=True))
        print(json.dumps(dict(d=d, eps=eps, N=N, **Th[N], sec=round(time.time() - t0, 1))), file=sys.stderr, flush=True)
    out["T_bottom"] = {str(k): v for k, v in Th.items()}
    out["T_h_bottom"] = Th[512]["T_h"]
    out["T_fl_bottom"] = Th[512]["T_fl"]
    out["wall_seconds"] = time.time() - t0
    with open(outp, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("logu_coef",)}), flush=True)


if __name__ == "__main__":
    main()
