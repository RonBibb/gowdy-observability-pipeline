"""Route B1: T-level H^s lower bounds on finite sections (float64, numerically observed).

T(gamma) = (q(D) Z(a), <Z_t(a), nu_a>) for the backward solution of the homogeneous reference L_h (Bessel-0 for the dP
component, flat for e^P dQ) from Z(c) = 0, Z_t(c) = gamma n_c (TE section 3, HR section 3). Leading-order tangents:
V0 = U_th(c)/eps at leading order (H2 section 3), nu_a = U_th(a)/|U_th(a)| exact at the stated eps (H2 section 4).

For s = 0..3 the script reports, on the input band |k| <= K (all output modes kept up to the decay of the tangents):
  kg_s = min ||T gamma||_{H^s} / ||gamma||_{H^s}             (gamma form; level-s free bound of the induction)
  kn_s = min ||T gamma||_{H^s} / ||gamma n_c||_{H^s}          (g form; input measured as the terminal vector field)
H^s norms: sum_k <k>^{2s} |u_k|^2 with normalized Fourier coefficients, the q weight kept on the position part.
A finite input band gives an upper bound for the infimum over all inputs (numerically observed only).

usage: python -B b1_tlevel.py EPS LAM d K [L] > out.json
"""
import json
import math
import sys
import time

import numpy as np
from scipy.special import j0, j1, y0, y1

A0 = 2.0


def pk(k, t, a=A0):
    """p_k(t): t p'' + p' + k^2 t p = 0, p(a) = 1, p'(a) = 0."""
    return (math.pi * k * a / 2) * (j1(k * a) * y0(k * t) - y1(k * a) * j0(k * t))


def leading_tangent(eps, lam, d, th):
    c = A0 + d
    A1, A2 = pk(1, c), pk(2, c)
    E = math.exp(0.2 - 0.5 * math.log(c / A0))
    V1 = -A1 * np.sin(th) - 2 * lam * A2 * np.sin(2 * th)
    V2 = E * (math.cos(d) * np.cos(th) + 2 * lam * math.cos(2 * d) * np.cos(2 * th))
    return V1, V2


def initial_tangent(eps, lam, th):
    h = np.cos(th) + lam * np.cos(2 * th)
    V1 = -np.sin(th) - 2 * lam * np.sin(2 * th)
    V2 = math.exp(0.2) * np.exp(eps * h) * (np.cos(th) + 2 * lam * np.cos(2 * th))
    return V1, V2


def bessel_propagators(ks, a, c):
    """S_k = -w_k(c), C_k = u_k(c) for z'' + (k^2 + 1/(4 t^2)) z = 0; u(a) = 1, u'(a) = 0; w(a) = 0, w'(a) = 1."""
    S = np.zeros(len(ks))
    C = np.zeros(len(ks))
    for i, k in enumerate(ks):
        k = abs(int(k))
        if k == 0:
            # z = sqrt(t)(al + be log t), z' = (al + be log t)/(2 sqrt t) + be/sqrt(t)
            def zz(al, be, t):
                return math.sqrt(t) * (al + be * math.log(t)), (al + be * math.log(t)) / (2 * math.sqrt(t)) + be / math.sqrt(t)
            M = np.array([[math.sqrt(a), math.sqrt(a) * math.log(a)],
                          [1 / (2 * math.sqrt(a)), math.log(a) / (2 * math.sqrt(a)) + 1 / math.sqrt(a)]])
        else:
            def zz(al, be, t, k=k):
                yv = al * j0(k * t) + be * y0(k * t)
                yd = -k * (al * j1(k * t) + be * y1(k * t))
                return math.sqrt(t) * yv, yv / (2 * math.sqrt(t)) + math.sqrt(t) * yd
            M = np.array([[math.sqrt(a) * j0(k * a), math.sqrt(a) * y0(k * a)],
                          [j0(k * a) / (2 * math.sqrt(a)) - math.sqrt(a) * k * j1(k * a),
                           y0(k * a) / (2 * math.sqrt(a)) - math.sqrt(a) * k * y1(k * a)]])
        u = np.linalg.solve(M, [1.0, 0.0])
        w = np.linalg.solve(M, [0.0, 1.0])
        C[i] = zz(u[0], u[1], c)[0]
        S[i] = -zz(w[0], w[1], c)[0]
    return S, C


def fourier_coeffs(f, n):
    return np.fft.fft(f) / n


def toeplitz_block(fh, n, rows, cols):
    """Matrix of multiplication by f (normalized coefficients fh on an n-grid, index mod n) from modes cols to rows."""
    idx = (rows[:, None] - cols[None, :]) % n
    return fh[idx]


QUOTIENT = True       # also compute the quotient-norm variant kq_s
CONFIG_A = False      # True: configuration A (position output q Z(a) only; route 1's quarter-turn setting)
FLAT_REF = False      # True: flat reference for both components (route 1's configuration-A reference)
LCAP, LACAP = 10 ** 9, 10 ** 9   # optional caps on the tangent bandwidths (set by callers for evolved tangents)
TANGENT_HOOK = None   # callable (eps, lam, d, th) -> (V1, V2) replacing the leading tangent (true background)


def build(eps, lam, d, K, L=None, nfft=None):
    c = A0 + d
    if nfft is None:
        nfft = 1 << int(math.ceil(math.log2(8 * (K + 600))))
    th = 2 * math.pi * np.arange(nfft) / nfft
    V1, V2 = (TANGENT_HOOK or leading_tangent)(eps, lam, d, th)
    nr = np.hypot(V1, V2)
    nu1, nu2 = V1 / nr, V2 / nr
    n1, n2 = -nu2, nu1
    W1, W2 = initial_tangent(eps, lam, th)
    na = np.hypot(W1, W2)
    a1, a2 = W1 / na, W2 / na
    fh = {k: fourier_coeffs(v, nfft) for k, v in dict(n1=n1, n2=n2, a1=a1, a2=a2).items()}
    kk = np.fft.fftfreq(nfft, 1.0 / nfft).round().astype(int)
    if L is None:
        mag = np.maximum(np.abs(fh["n1"]), np.abs(fh["n2"]))
        big = np.nonzero(mag > 1e-15)[0]
        L = int(np.max(np.abs(kk[big])))
        maga = np.maximum(np.abs(fh["a1"]), np.abs(fh["a2"]))
        La = int(np.max(np.abs(kk[np.nonzero(maga > 1e-15)[0]])))
        # cap: an evolved (numerical) tangent has a noise floor near 1e-13 in its high Fourier modes, which the
        # H^s weights amplify; the physical coefficients are below 1e-15 beyond |j| ~ 130 (leading tangent)
        L, La = min(L, LCAP), min(La, LACAP)
    else:
        La = L
    kin = np.arange(-K, K + 1)
    kmid = np.arange(-(K + L), K + L + 1)
    kout = np.arange(-(K + L + La), K + L + La + 1)
    Mn1 = toeplitz_block(fh["n1"], nfft, kmid, kin)
    Mn2 = toeplitz_block(fh["n2"], nfft, kmid, kin)
    Ma1 = toeplitz_block(fh["a1"], nfft, kout, kmid)
    Ma2 = toeplitz_block(fh["a2"], nfft, kout, kmid)
    S1, C1 = bessel_propagators(kmid, A0, c)
    if FLAT_REF:
        S1 = np.where(kmid == 0, -d, -np.sin(kmid * d) / np.where(kmid == 0, 1, kmid))
        C1 = np.cos(kmid * d)
    S2 = np.where(kmid == 0, -d, -np.sin(kmid * d) / np.where(kmid == 0, 1, kmid))
    C2 = np.cos(kmid * d)
    q = np.maximum(1.0 / d, np.abs(kmid).astype(float))
    pos1 = (q * S1)[:, None] * Mn1
    pos2 = (q * S2)[:, None] * Mn2
    vel = Ma1 @ (C1[:, None] * Mn1) + Ma2 @ (C2[:, None] * Mn2)
    meta = dict(nfft=nfft, L=L, La=La, min_V0=float(nr.min()), argmin_V0=float(th[np.argmin(nr)]),
                tail_n=float(np.max(np.maximum(np.abs(fh["n1"]), np.abs(fh["n2"]))[np.abs(kk) > L])),
                tail_a=float(np.max(np.maximum(np.abs(fh["a1"]), np.abs(fh["a2"]))[np.abs(kk) > La])))
    # pointwise kappa_D on the grid (TE section 3)
    sh = int(round(d / (2 * math.pi) * nfft))
    kout2 = np.arange(-(K + L + 2 * La), K + L + 2 * La + 1)
    Lift1 = toeplitz_block(fh["a1"], nfft, kout2, kout)      # u -> nu_a u (component 1)
    Lift2 = toeplitz_block(fh["a2"], nfft, kout2, kout)
    Nv1 = toeplitz_block(-fh["a2"], nfft, kout2, kout)       # v -> n_a v, n_a = J nu_a = (-a2, a1)
    Nv2 = toeplitz_block(fh["a1"], nfft, kout2, kout)
    return dict(kin=kin, kmid=kmid, kout=kout, kout2=kout2, pos1=pos1, pos2=pos2, vel=vel, Mn1=Mn1, Mn2=Mn2,
                Lift1=Lift1, Lift2=Lift2, Nv1=Nv1, Nv2=Nv2,
                n1=n1, n2=n2, a1=a1, a2=a2, th=th, meta=meta, S1=S1, C1=C1)


def kappa_D_grid(eps, lam, d, n=1 << 16):
    th = 2 * math.pi * np.arange(n) / n
    def nc(x):
        V1, V2 = leading_tangent(eps, lam, d, x)
        r = np.hypot(V1, V2)
        return -V2 / r, V1 / r
    W1, W2 = initial_tangent(eps, lam, th)
    r = np.hypot(W1, W2)
    a1, a2 = W1 / r, W2 / r
    p1, p2 = nc(th + d)
    m1, m2 = nc(th - d)
    ap = p1 * a1 + p2 * a2
    am = m1 * a1 + m2 * a2
    return float(math.sqrt(0.5 * np.min(ap ** 2 + am ** 2)))


def levels(B, smax=3):
    kin, kmid, kout = B["kin"], B["kmid"], B["kout"]
    out = []
    for s in range(smax + 1):
        win = (1.0 + kin.astype(float) ** 2) ** (s / 2)
        wmid = (1.0 + kmid.astype(float) ** 2) ** (s / 2)
        wout = (1.0 + kout.astype(float) ** 2) ** (s / 2)
        blocks = [wmid[:, None] * B["pos1"], wmid[:, None] * B["pos2"]]
        if not CONFIG_A:
            blocks.append(wout[:, None] * B["vel"])
        A = np.concatenate(blocks, axis=0)
        # gamma form
        Ag = A / win[None, :]
        _, sv, Vh = np.linalg.svd(Ag, full_matrices=False)
        x = Vh[-1].conj()
        wx = np.abs(x) ** 2
        wx /= wx.sum()
        K = int(kin.max())
        rec = dict(s=s, kg=float(sv[-1]), kg_next=float(sv[-2]),
                   kg_mass_above_K2=float(wx[np.abs(kin) > K // 2].sum()), kg_peak=int(kin[np.argmax(wx)]))
        # g form: input norm ||gamma n_c||_{H^s} = ||[wmid Mn1; wmid Mn2] gamma||
        Bm = np.concatenate([wmid[:, None] * B["Mn1"], wmid[:, None] * B["Mn2"]], axis=0)
        Qb, Rb = np.linalg.qr(Bm)
        An = np.linalg.solve(Rb.T, A.T).T      # A Rb^{-1}
        _, svn, Vhn = np.linalg.svd(An, full_matrices=False)
        y = np.linalg.solve(Rb, Vhn[-1].conj())
        wy = np.abs(y) ** 2 * win ** 2
        wy /= wy.sum()
        rec.update(kn=float(svn[-1]), kn_next=float(svn[-2]), kn_mass_above_K2=float(wy[np.abs(kin) > K // 2].sum()),
                   kn_peak=int(kin[np.argmax(wy)]))
        # quotient-norm variant: velocity output measured by inf ||w||_{H^s} over lifts w with <w, nu_a> = u
        if QUOTIENT and not CONFIG_A:
            wout2 = (1.0 + B["kout2"].astype(float) ** 2) ** (s / 2)
            Bv = np.concatenate([wout2[:, None] * B["Nv1"], wout2[:, None] * B["Nv2"]], axis=0)
            Qv, _ = np.linalg.qr(Bv)
            Lu = np.concatenate([wout2[:, None] * (B["Lift1"] @ B["vel"]), wout2[:, None] * (B["Lift2"] @ B["vel"])], axis=0)
            Lu = Lu - Qv @ (Qv.conj().T @ Lu)
            Aq = np.concatenate([wmid[:, None] * B["pos1"], wmid[:, None] * B["pos2"], Lu], axis=0)
            Aqn = np.linalg.solve(Rb.T, Aq.T).T
            _, svq, Vhq = np.linalg.svd(Aqn, full_matrices=False)
            yq = np.linalg.solve(Rb, Vhq[-1].conj())
            wq = np.abs(yq) ** 2 * win ** 2
            wq /= wq.sum()
            rec.update(kq=float(svq[-1]), kq_next=float(svq[-2]), kq_mass_above_K2=float(wq[np.abs(kin) > K // 2].sum()),
                       kq_peak=int(kin[np.argmax(wq)]))
        out.append(rec)
    return out


if __name__ == "__main__":
    t0 = time.time()
    eps, lam, d, K = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    L = int(sys.argv[5]) if len(sys.argv) > 5 else None
    B = build(eps, lam, d, K, L)
    res = dict(eps=eps, lam=lam, d=d, K=K, meta=B["meta"], kappa_D_grid=kappa_D_grid(eps, lam, d), levels=levels(B))
    res["wall_s"] = time.time() - t0
    print(json.dumps(res, indent=1))
