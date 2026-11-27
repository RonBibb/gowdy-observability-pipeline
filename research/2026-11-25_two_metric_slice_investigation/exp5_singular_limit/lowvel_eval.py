"""Independent evaluator for the low-velocity tail proposition (low_velocity_tail.tex).

Experiment 5 of the two-metric-slice investigation. Written from the equations, not from the paper's driver.

Conventions (master l.56, l.89-97; tail l.15-31): tau = -log t, r = tau - tau0, positive lambda_tau convention
  lambda_tau = P_tau^2 + e^{-2tau} P_th^2 + e^{2P}(Q_tau^2 + e^{-2tau} Q_th^2),
  lambda_th  = 2 (P_tau P_th + e^{2P} Q_tau Q_th).
Theorem variables V = P_tau, W = e^{-tau} P_th, X = e^P Q_tau, Y = e^{P-tau} Q_th, Z = (V - v*, W, X, Y).
Limits (tail l.43-47): v = lim P_tau, p = lim (P - r v), q = lim Q, lambda_inf = lim (lambda - r v^2),
Pi_inf = lim e^{2P} Q_tau.

Pieces:
  * norms, A_s, delta and the smallness test with the optimal free speed v*;
  * a pseudo-spectral tau integrator for the second-order wave-map form (P, P_tau, Q, Q_tau, lambda), with a
    fixed-step Gragg-Bulirsch-Stoer scheme, full complex FFTs and any float dtype (complex128 or clongdouble);
  * limits and their linear response along a direction by the complex-step method (exact derivative of the
    discrete map, no subtraction);
  * closed-form geodesic-image histories (exact_inhomogeneous.tex) and their Gowdy-to-Ernst images
    (rank_two.tex eq. (ernst)), with closed-form asymptotic fields.
"""
import math

import mpmath as mp
import numpy as np
from scipy.special import j0, j1, y0, y1

EULER = 0.57721566490153286060651209008240243


# --------------------------------------------------------------------------------------------- norms
def A_s(s):
    """Algebra/embedding constant of low_velocity_tail.tex l.24."""
    return 2.0**s*math.sqrt(1.0 + 2.0*(1.0 + 1.0/(2.0*s - 3.0)))


def delta_radius(s, vstar):
    """Smallness radius delta = min(v*, 1-v*)/(16 A_s) (tail l.36)."""
    return min(vstar, 1.0 - vstar)/(16.0*A_s(s))


def coefficients(values):
    values = np.asarray(values)
    return np.fft.fft(values, axis=-1)/values.shape[-1]


def wavenumbers(n):
    return np.fft.fftfreq(n, 1.0/n)


def hs_norm(fields, s):
    """sqrt(sum over components and k of (1+k^2)^s |f_k|^2), normalized coefficients (tail l.21-23)."""
    c = coefficients(fields)
    k = wavenumbers(c.shape[-1])
    return float(np.sqrt(np.sum(np.abs(c)**2*(1.0 + k*k)**s)))


def smallness(V, W, X, Y, s=3):
    """Test ||Z(tau0)||_{H^s} < delta_s(v*) with the best v* in (0,1).

    With m the circle mean of V and F^2 the rest of ||Z||^2, ||Z||^2 = (m - v*)^2 + F^2. On v* <= 1/2 the ratio
    ||Z||/delta is sqrt((m-v)^2+F^2)/v up to 16 A_s, with its only critical point at v = m + F^2/m; on v* >= 1/2
    the mirror point is v = 1 - ((1-m) + F^2/(1-m)). The minimum is at one of these or at 1/2, and a dense grid
    confirms it.
    """
    V, W, X, Y = (np.asarray(f, dtype=float) for f in (V, W, X, Y))
    n = V.shape[-1]
    k = wavenumbers(n)
    weight = (1.0 + k*k)**s
    cV = coefficients(V)
    mean = float(cV[0].real)
    rest = float(np.sum(np.abs(cV[1:])**2*weight[1:]))
    transverse = {name: float(np.sum(np.abs(coefficients(f))**2*weight))
                  for name, f in (("W", W), ("X", X), ("Y", Y))}
    F2 = rest + sum(transverse.values())

    def norm(v):
        return math.sqrt((mean - v)**2 + F2)

    def ratio(v):
        return norm(v)/delta_radius(s, v)

    candidates = [0.5]
    if mean > 0:
        c1 = mean + F2/mean
        if 0 < c1 <= 0.5:
            candidates.append(c1)
    if mean < 1:
        c2 = 1.0 - ((1.0 - mean) + F2/(1.0 - mean))
        if 0.5 <= c2 < 1:
            candidates.append(c2)
    best = min(candidates, key=ratio)
    grid = np.linspace(1e-6, 1 - 1e-6, 20001)
    grid_min = min(ratio(v) for v in grid)
    density = np.asarray(V*W + X*Y)
    return {"s": s, "A_s": A_s(s), "mean_V": mean, "fluctuation_norm": math.sqrt(F2),
            "V_fluctuation_norm": math.sqrt(rest),
            "W_norm": math.sqrt(transverse["W"]), "X_norm": math.sqrt(transverse["X"]),
            "Y_norm": math.sqrt(transverse["Y"]),
            "best_vstar": best, "Z_norm_at_best": norm(best), "delta_at_best": delta_radius(s, best),
            "ratio_rho": ratio(best), "grid_check_min_ratio": grid_min,
            "holds": ratio(best) < 1.0, "margin_delta_minus_norm": delta_radius(s, best) - norm(best),
            "momentum_density_mean": float(np.mean(density)),
            "sup_abs_V_minus_vstar": float(np.max(np.abs(V - best)))}


def structural_lower_bound(mean_V, s=3):
    """rho >= |m - v*|/delta(v*) minimized over v*; equals 16 A_s when m is 0 or 1."""
    vals = [abs(mean_V - v)/delta_radius(s, v) for v in np.linspace(1e-6, 1 - 1e-6, 200001)]
    return float(min(vals))


# ------------------------------------------------------------------------------------- spectral tools
class Spectral:
    """Real-FFT spectral calculus on n equally spaced angles; dealiasing keeps |k| <= kmax."""

    def __init__(self, n, real_dtype=np.float64, kmax=None):
        self.n = n
        self.rd = real_dtype
        k = np.arange(n//2 + 1).astype(real_dtype)
        kd = k.copy()
        if n % 2 == 0:
            kd[-1] = 0
        self.ik = 1j*kd
        self.mk2 = -(k*k) + 0j*k
        self.kmax = n//3 if kmax is None else kmax
        self.mask = (np.arange(n//2 + 1) <= self.kmax).astype(real_dtype)
        self.theta = (2*np.pi*np.arange(n)/n)

    def d1(self, f):
        return np.fft.irfft(self.ik*np.fft.rfft(f, axis=-1), n=self.n, axis=-1)

    def d12(self, f):
        F = np.fft.rfft(f, axis=-1)
        return (np.fft.irfft(self.ik*F, n=self.n, axis=-1),
                np.fft.irfft(self.mk2*F, n=self.n, axis=-1))

    def project(self, f):
        return np.fft.irfft(self.mask*np.fft.rfft(f, axis=-1), n=self.n, axis=-1)

    def primitive(self, f):
        """Zero-mean periodic primitive and the circle mean of f (the momentum defect)."""
        F = np.fft.rfft(f, axis=-1)
        mean = F[..., 0].real/self.n
        G = np.zeros_like(F)
        G[..., 1:] = F[..., 1:]/np.where(self.ik[1:] == 0, 1, self.ik[1:])
        if self.n % 2 == 0:
            G[..., -1] = 0
        return np.fft.irfft(G, n=self.n, axis=-1), mean


# ------------------------------------------------------------------------------------- tau evolution
class TauSolver:
    """Second-order wave-map form in tau for y = (P, P_tau, Q, Q_tau, lambda), real arrays.

    A 10-row state carries the tangent-linear system dy alongside, integrated by the same fixed-step scheme,
    so the tangent is the exact derivative of the discrete map. Dealiasing (truncate=True) applies the
    |k| <= kmax projection to every right-hand side and to the state after every macro step; projecting
    the state is required, because a projected right-hand side alone leaves round-off frozen in the
    discarded modes (no damping acts on them) and e^{2P} then amplifies it in Pi = e^{2P} Q_tau.
    """

    def __init__(self, n, real_dtype=np.float64, kmax=None, truncate=True, nseq=(2, 4, 6, 8, 10, 12, 14, 16),
                 h_max=0.5, cfl=1.0, c=0.0):
        self.sp = Spectral(n, real_dtype, kmax)
        self.rd = real_dtype
        self.truncate = truncate
        self.nseq = nseq
        self.h_max = h_max
        self.cfl = cfl
        self.c = real_dtype(c)
        self.tau_ref = real_dtype(0)
        self.evaluations = 0

    # The integrated state is the residual (P - c r, P_tau - c, Q, Q_tau, lambda - c^2 r), r = tau - tau_ref,
    # so that the stored numbers stay small for a background of speed near c; tangent rows are unchanged.
    def to_residual(self, y):
        y = np.array(y, dtype=self.rd)
        y[1] = y[1] - self.c
        return y

    def to_physical(self, y, tau):
        r = self.rd(tau) - self.tau_ref
        y = np.array(y, dtype=self.rd)
        y[0] = y[0] + self.c*r
        y[1] = y[1] + self.c
        y[4] = y[4] + self.c*self.c*r
        return y

    def rhs(self, tau, Y):
        self.evaluations += 1
        sp = self.sp
        r = tau - self.tau_ref
        P, Pt, Q, Qt = Y[0] + self.c*r, Y[1] + self.c, Y[2], Y[3]
        Pth, Pthth = sp.d12(Y[0])
        Qth, Qthth = sp.d12(Q)
        e2 = np.exp(-2*tau)
        E = np.exp(2*P)
        A = Qt*Qt - e2*Qth*Qth
        B = Qt*Qt + e2*Qth*Qth
        rows = [Y[1], e2*Pthth + E*A, Qt, e2*Qthth - 2*Pt*Qt + 2*e2*Pth*Qth,
                (2*self.c + Y[1])*Y[1] + e2*Pth*Pth + E*B]
        if Y.shape[0] == 10:
            dP, dPt, dQ, dQt = Y[5], Y[6], Y[7], Y[8]
            dPth, dPthth = sp.d12(dP)
            dQth, dQthth = sp.d12(dQ)
            dA = 2*Qt*dQt - 2*e2*Qth*dQth
            dB = 2*Qt*dQt + 2*e2*Qth*dQth
            rows += [dPt,
                     e2*dPthth + 2*E*dP*A + E*dA,
                     dQt,
                     e2*dQthth - 2*(dPt*Qt + Pt*dQt) + 2*e2*(dPth*Qth + Pth*dQth),
                     2*Pt*dPt + 2*e2*Pth*dPth + 2*E*dP*B + E*dB]
        out = np.stack(rows)
        if self.truncate:
            out = sp.project(out)
        return out

    def gbs(self, tau, y, H):
        f0 = self.rhs(tau, y)
        table = []
        for j, nj in enumerate(self.nseq):
            h = H/self.rd(nj)
            z0 = y
            z1 = y + h*f0
            for m in range(1, nj):
                z0, z1 = z1, z0 + 2*h*self.rhs(tau + m*h, z1)
            row = [(z0 + z1 + h*self.rhs(tau + H, z1))/2]
            for kk in range(1, j + 1):
                ratio = self.rd((nj/self.nseq[j - kk])**2)
                row.append(row[kk - 1] + (row[kk - 1] - table[j - 1][kk - 1])/(ratio - 1))
            table.append(row)
        best = table[-1][-1]
        scale = np.maximum(np.max(np.abs(best), axis=-1, keepdims=True), 1e-300)
        err = float(np.max(np.abs(best - table[-1][-2])/scale))
        if self.truncate:
            best = self.sp.project(best)
        return best, err

    def step_size(self, tau):
        omega = float(np.exp(-float(tau)))*self.sp.kmax
        return min(self.h_max, self.cfl/omega) if omega > 0 else self.h_max

    def evolve(self, tau0, y0, tau_targets):
        """Integrate from tau0 through the ordered targets (all >= tau0 or all <= tau0).

        y0 is the physical state at tau0; the returned states are residual states (see to_residual).
        """
        tau = self.rd(tau0)
        self.tau_ref = self.rd(tau0)
        y = self.to_residual(y0)
        if self.truncate:
            y = self.sp.project(y)
        out, errs = [], []
        direction = 1 if tau_targets[-1] >= tau0 else -1
        for target in tau_targets:
            target = self.rd(target)
            while direction*(target - tau) > 0:
                H = self.rd(self.step_size(tau if direction > 0 else target))
                if direction*(tau + direction*H - target) > 0:
                    H = abs(target - tau)
                y, e = self.gbs(tau, y, direction*H)
                errs.append(e)
                tau = tau + direction*H
            out.append(y.copy())
        return out, (max(errs) if errs else 0.0)


def initial_state(sp, P, Ptau, Q, Qtau, anchor=0.0, anchor_index=0, direction=None, anchor_direction=0.0):
    """lambda(tau0, .) from the momentum-constraint primitive plus the scalar anchor (tail l.175-178).

    Returns the 5-row state, or the 10-row state with the linearized lambda when a direction is given.
    """
    rd = sp.rd
    P, Ptau, Q, Qtau = (np.asarray(f, dtype=rd) for f in (P, Ptau, Q, Qtau))
    Pth, Qth = sp.d1(P), sp.d1(Q)
    E = np.exp(2*P)
    density = 2*(Ptau*Pth + E*Qtau*Qth)
    lam, defect = sp.primitive(density)
    lam = lam + (anchor - lam[anchor_index])
    state = [P, Ptau, Q, Qtau, lam]
    info = {"momentum_defect": float(defect)}
    if direction is not None:
        dP, dPt, dQ, dQt = (np.asarray(f, dtype=rd) for f in direction)
        dPth, dQth = sp.d1(dP), sp.d1(dQ)
        ddens = 2*(dPt*Pth + Ptau*dPth + E*(2*dP*Qtau*Qth + dQt*Qth + Qtau*dQth))
        dlam, ddefect = sp.primitive(ddens)
        dlam = dlam + (anchor_direction - dlam[anchor_index])
        state += [dP, dPt, dQ, dQt, dlam]
        info["momentum_defect_direction"] = float(ddefect)
    return np.stack(state), info


def Z_fields(sp, y, tau):
    """(V, W, X, Y) and, for a 10-row state, their linearizations."""
    P, Pt, Q, Qt = y[0], y[1], y[2], y[3]
    e = np.exp(-tau)
    Pth, Qth = sp.d1(P), sp.d1(Q)
    eP = np.exp(P)
    Z = [Pt, e*Pth, eP*Qt, e*eP*Qth]
    if y.shape[0] == 10:
        dP, dPt, dQ, dQt = y[5], y[6], y[7], y[8]
        dZ = [dPt, e*sp.d1(dP), eP*(dP*Qt + dQt), e*eP*(dP*Qth + sp.d1(dQ))]
        return Z, dZ
    return Z, None


def limits_from_state(y, r, c=0.0):
    """Finite-depth (v, p, q, lambda_inf, Pi_inf) at r = tau - tau0 from a residual state, with linearizations.

    With Pbar = P - c r, U = P_tau - c, Lbar = lambda - c^2 r: v = c + U, p = P - r v = Pbar - r U,
    lambda - r v^2 = Lbar - r (2 c U + U^2), Pi = e^{2(Pbar + c r)} Q_tau.
    """
    Pb, U, Q, Qt, Lb = y[0], y[1], y[2], y[3], y[4]
    E = np.exp(2*(Pb + c*r))
    base = np.stack((c + U, Pb - r*U, Q, Lb - r*(2*c + U)*U, E*Qt))
    if y.shape[0] == 10:
        dP, dPt, dQ, dQt, dlam = y[5], y[6], y[7], y[8], y[9]
        resp = np.stack((dPt, dP - r*dPt, dQ, dlam - 2*r*(c + U)*dPt, E*(2*dP*Qt + dQt)))
        return base, resp
    return base, None


FIELD_NAMES = ("v", "p", "q", "lambda_inf", "Pi_inf")


def theorem_orders(s=3):
    """Target orders of tail l.48-49: v, p in H^{s-1}; q in H^s; lambda_inf in H^{s-1}; Pi_inf in H^{s-2}."""
    return (s - 1, s - 1, s, s - 1, s - 2)


def momentum_identity_error(sp, fields, order=1):
    """H^order norm of d_th lambda_inf - 2 v d_th p - 2 Pi_inf d_th q (tail eq. (tail-momentum))."""
    v, p, q, lam, Pi = (np.asarray(f, dtype=sp.rd) for f in fields)
    resid = sp.d1(lam) - 2*v*sp.d1(p) - 2*Pi*sp.d1(q)
    return hs_norm(np.asarray(resid, dtype=float), order)


def run_limits(solver, tau0, P, Ptau, Q, Qtau, depths, anchor=0.0, direction=None, anchor_direction=0.0):
    """Limits at the requested depths r, with the exact linear response along an optional direction.

    direction = (dP, dPtau, dQ, dQtau) at tau0; the induced change of lambda(tau0) through the momentum
    primitive is included, and anchor_direction moves the scalar anchor.
    """
    sp = solver.sp
    y0, info = initial_state(sp, P, Ptau, Q, Qtau, anchor=anchor, direction=direction,
                             anchor_direction=anchor_direction)
    Z0, dZ0 = Z_fields(sp, y0, solver.rd(tau0))
    taus = [tau0 + r for r in depths]
    states, err = solver.evolve(tau0, y0, taus)
    pairs = [limits_from_state(st, solver.rd(r), solver.c) for st, r in zip(states, depths)]
    out = {"depths": list(depths), "base": [b for b, _ in pairs], "initial_Z": Z0, "initial_lambda": y0[4],
           "gbs_max_relative_step_error": err, **info}
    if direction is not None:
        out["response"] = [d for _, d in pairs]
        out["initial_Z_response"] = dZ0
        out["initial_PQlambda_response"] = [y0[5], y0[7], y0[9]]
    return out


# ------------------------------------------------------------------------------- exact geodesic images
class GeodesicImage:
    """U = gamma(w), w = c0 log(t/a) + sum_j eps_j u_{k_j}(t) cos(k_j th + phi_j) (exact_inhomogeneous.tex).

    gamma: hyperbolic geodesic through (P0, Q0) with orthonormal tangent components (g, q) and speed
    sigma = (g^2+q^2)^{1/2}; closed form e^{P-P0} = F(w) = cosh(sigma w) + (g/sigma) sinh(sigma w),
    Q - Q0 = e^{-P0} (q/sigma) sinh(sigma w)/F(w) (checked symbolically in derive_check.py).
    ernst=True applies rank_two.tex eq. (ernst) (requires c0 = 0): in theorem variables
    (V, W, X, Y) -> (1-V, -W, -Y, -X).
    """

    def __init__(self, a, modes, P0=0.0, Q0=0.0, g=1.0, q=0.0, c0=0.0, ernst=False, lam_anchor=0.0,
                 ernst_anchor=0.0):
        self.a, self.modes = float(a), [(int(k), float(e), float(ph)) for k, e, ph in modes]
        self.P0, self.Q0, self.g, self.q, self.c0 = float(P0), float(Q0), float(g), float(q), float(c0)
        self.sigma = math.hypot(self.g, self.q)
        self.ernst = ernst
        self.lam_anchor = lam_anchor
        self.ernst_anchor = ernst_anchor
        if ernst and c0 != 0:
            raise ValueError("Ernst image needs a zero-mean phase")
        self.tau0 = -math.log(self.a)

    # mode functions
    def mode(self, k, t):
        za = k*self.a
        u = math.pi/2*(j0(za)*y0(k*t) - y0(za)*j0(k*t))
        tu = math.pi/2*k*t*(-j0(za)*y1(k*t) + y0(za)*j1(k*t))
        return u, tu

    def phase(self, t, theta):
        """w, t w_t and w_th on the angles."""
        w = self.c0*math.log(t/self.a) + 0*theta
        tw = self.c0 + 0*theta
        wth = 0*theta
        for k, e, ph in self.modes:
            u, tu = self.mode(k, t)
            w = w + e*u*np.cos(k*theta + ph)
            tw = tw + e*tu*np.cos(k*theta + ph)
            wth = wth - e*k*u*np.sin(k*theta + ph)
        return w, tw, wth

    def seed_geodesic(self, w):
        s, g, q = self.sigma, self.g, self.q
        # log F(w) evaluated stably for large |w|
        lp = np.log((1 + g/s)/2) if g/s > -1 else -np.inf
        lm = np.log((1 - g/s)/2) if g/s < 1 else -np.inf
        logF = np.logaddexp(lp + s*w, lm - s*w)
        Pw = (np.exp(lp + s*w - logF) - np.exp(lm - s*w - logF))*s   # sigma (sinh + g/s cosh)/F
        inv_F = np.exp(-logF)
        sinh_over_F = (np.exp(s*w - logF) - np.exp(-s*w - logF))/2
        P = self.P0 + logF
        Q = self.Q0 + math.exp(-self.P0)*(q/s)*sinh_over_F
        return P, Q, Pw, q*inv_F   # last: e^P Q_w (orthonormal transverse component)

    def Z(self, t, theta):
        """(V, W, X, Y) at areal time t for the seed or its Ernst image."""
        w, tw, wth = self.phase(t, theta)
        P, Q, Pw, eQw = self.seed_geodesic(w)
        wtau = -tw
        V = Pw*wtau
        W = t*Pw*wth
        X = eQw*wtau
        Y = t*eQw*wth
        if self.ernst:
            return 1 - V, -W, -Y, -X
        return V, W, X, Y

    def fields(self, t, theta):
        """(P, Q, P_tau, Q_tau) of the seed or its Ernst image at areal time t (Ernst Q up to its constant)."""
        w, tw, wth = self.phase(t, theta)
        P, Q, Pw, eQw = self.seed_geodesic(w)
        Ptau = -Pw*tw
        Qtau = -eQw*np.exp(-P)*tw
        if not self.ernst:
            return P, Q, Ptau, Qtau
        C = self.q*math.exp(self.P0)
        # Qtil_th = C t w_t ; Qtil_t = C t w_th ; Qtil from the closed time integral of the mode sums
        Qtil = 0*theta
        for k, e, ph in self.modes:
            u, tu = self.mode(k, t)
            Qtil = Qtil + C*e*tu*np.sin(k*theta + ph)/k
        Ptil = -P - math.log(t)
        Qtil_tau = -C*t*t*wth   # Qtil_tau = -t Qtil_t with Qtil_t = C t w_th
        return Ptil, Qtil, 1 - Ptau, Qtil_tau

    def asymptotic_AB(self, theta):
        A = -self.c0 + 0*theta
        B = self.c0*self.tau0 + 0*theta
        for k, e, ph in self.modes:
            za = k*self.a
            beta = j0(za)*(math.log(k/2) + EULER) - math.pi/2*y0(za)
            A = A - e*j0(za)*np.cos(k*theta + ph)
            B = B + e*beta*np.cos(k*theta + ph)
        return A, B

    def lambda_tail_integrals(self, dps=30):
        """Mode integrals over tau in [tau0, inf) needed for lambda_inf (seed), in the t variable."""
        mp.mp.dps = dps
        a = mp.mpf(self.a)
        data = []
        for k, e, ph in self.modes:
            za = k*a
            J, Yv = mp.besselj(0, za), mp.bessely(0, za)
            data.append((k, J, Yv))

        def tu(i, t):
            k, J, Yv = data[i]
            return mp.pi/2*k*t*(-J*mp.bessely(1, k*t) + Yv*mp.besselj(1, k*t))

        def u(i, t):
            k, J, Yv = data[i]
            return mp.pi/2*(J*mp.bessely(0, k*t) - Yv*mp.besselj(0, k*t))

        m = len(data)
        I1 = [mp.quad(lambda t: (tu(i, t) - data[i][1])/t, [0, a/16, a/4, a]) for i in range(m)]
        I2 = [[mp.quad(lambda t: (tu(i, t) - data[i][1])*(tu(j, t) + data[j][1])/t, [0, a/16, a/4, a])
               for j in range(m)] for i in range(m)]
        I3 = [[mp.quad(lambda t: t*u(i, t)*u(j, t), [0, a/16, a/4, a]) for j in range(m)] for i in range(m)]
        return I1, I2, I3

    def seed_lambda_inf_minus_anchor(self, theta, integrals=None):
        """sigma^2 int_{tau0}^inf (w_tau^2 - A^2 + e^{-2tau} w_th^2) dtau, from the mode integrals.

        w_tau - A = -sum e_i (t u_i' - J0_i) c_i ; w_tau + A = -2 c0 - sum e_i (t u_i' + J0_i) c_i.
        """
        I1, I2, I3 = integrals or self.lambda_tail_integrals()
        cs = [np.cos(k*theta + ph) for k, e, ph in self.modes]
        ss = [np.sin(k*theta + ph) for k, e, ph in self.modes]
        es = [e for k, e, ph in self.modes]
        ks = [k for k, e, ph in self.modes]
        total = 0*theta
        for i in range(len(self.modes)):
            total = total + 2*self.c0*es[i]*cs[i]*float(I1[i])
            for j in range(len(self.modes)):
                total = total + es[i]*es[j]*cs[i]*cs[j]*float(I2[i][j])
                total = total + es[i]*es[j]*ks[i]*ks[j]*ss[i]*ss[j]*float(I3[i][j])
        return self.sigma**2*total

    def limits(self, theta, integrals=None):
        """Closed-form (v, p, q, lambda_inf, Pi_inf) with the common tau0 = -log a normalization."""
        A, B = self.asymptotic_AB(theta)
        s, g, q = self.sigma, self.g, self.q
        sg = np.sign(A)
        vertical = (q == 0.0)
        if vertical:
            v = g*A
            p = self.P0 + g*(A*self.tau0 + B)
            qlim = self.Q0 + 0*theta
        else:
            v = s*np.abs(A)
            p = self.P0 + s*np.abs(A)*self.tau0 + s*sg*B + np.log((1 + sg*g/s)/2)
            qlim = self.Q0 + math.exp(-self.P0)*q*sg/(s + sg*g)
        Pi = q*math.exp(self.P0)*A
        lam = self.lam_anchor + self.seed_lambda_inf_minus_anchor(theta, integrals)
        if not self.ernst:
            return {"v": v, "p": p, "q": qlim, "lambda_inf": lam, "Pi_inf": Pi, "A": A, "B": B}
        C = q*math.exp(self.P0)
        qt = 0*theta
        for k, e, ph in self.modes:
            qt = qt + C*e*j0(k*self.a)*np.sin(k*theta + ph)/k
        return {"v": 1 - v, "p": -p + self.tau0, "q": qt,
                "lambda_inf": self.ernst_anchor + (lam - self.lam_anchor) - 2*(p - self.P0),
                "Pi_inf": 0*theta, "A": A, "B": B,
                "note": "Pi_inf = -d_th q_seed: zero where A != 0, point masses at zeros of A"}


# ------------------------------------------------------------------------------- annulus placements
def annulus_roots(R, count, dps=30):
    """First `count` positive roots z of J0(z/R) Y0(z) - Y0(z/R) J0(z) (outer radius rescaled to one)."""
    mp.mp.dps = dps
    R = mp.mpf(R)
    f = lambda z: mp.besselj(0, z/R)*mp.bessely(0, z) - mp.bessely(0, z/R)*mp.besselj(0, z)
    upper = (count + 1)*mp.pi/(1 - 1/R)
    grid = [mp.mpf("0.01") + upper*i/4000 for i in range(4001)]
    vals = [f(z) for z in grid]
    roots = []
    for z1, z2, f1, f2 in zip(grid, grid[1:], vals, vals[1:]):
        if f1*f2 < 0:
            roots.append(mp.findroot(f, (z1, z2), solver="anderson"))
            if len(roots) == count:
                break
    return roots
