"""Adapting the circular reverse Duhamel estimate (full_metric_holonomy.tex, Prop. irrational-metric).

Kernel element of the terminal readings: V(c)=0 and, from lam_th(c)=0, D_tV(c) = gamma(th) n(th) with
n the unit normal to U_th(c,th).  Rescale Z = sqrt(t/c) V and evolve backward to a.  The kernel is
excluded if the frozen reverse transfer of (0, gamma n) has weighted position norm
    kappa_free = inf_gamma || q_k Z_frozen(a) || / ||gamma||,   q_k = max(1/d, |k|),
larger than the Duhamel correction  Pi (exp(Pi d (d D0 + D1)) - 1)  (Pi = frozen propagator bound).

Two frozen operators:
  'free'   : Z_tt - Z_thth = 0 (as in the paper), multipliers sin(k d)/k on both components, Pi = 2.
  'vertical': the epsilon=0 Ernst linearization, potentials 1/(4t^2) on e_P and -3/(4t^2) on e_Q
             (Bessel orders 0 and 1); Pi computed.
Rescaled covariant equation in the frame (D = d + omega J):
  Z_tt - Z_thth + 2 w_t J Z_t - 2 w_th J Z_th + M0 Z = 0,
  M0 = (dt w_t - dth w_th) J - (w_t^2 - w_th^2) I + I/(4t^2) + K,  K Z = -(|U_t|^2 Z - <Z,U_t>U_t) + (|U_th|^2 Z - <Z,U_th>U_th)
  D1 = 2 sup (w_t^2 + w_th^2)^{1/2},  D0 = sup ||M0 - frozen part||.

Usage: python -B backward_estimate.py <quotient> <eps> > out.json
"""
import json
import math
import platform
import sys
import time

import numpy as np
from scipy.special import jv, yv

from ernst_background import Ernst, golden_delay, convergent_denominators


def normal_field(bg, d, n_theta):
    c = bg.a + d
    th = 2 * np.pi * np.arange(n_theta) / (n_theta * bg.k0)
    F = bg.fields(c, th)
    U1, U2 = F["Pth"], np.exp(F["P"]) * F["Qth"]
    norm = np.hypot(U1, U2)
    return th, np.stack([-U2 / norm, U1 / norm]), float(norm.min()), float(norm.max())


def multipliers(bg, d, ks, kind):
    a, c = bg.a, bg.a + d
    ks = np.abs(np.asarray(ks, dtype=float))
    q = np.maximum(1 / d, ks)
    if kind == "free":
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(ks > 0, np.sin(ks * d) / np.where(ks > 0, ks, 1), d)
        return q * np.abs(m), q * np.abs(m)
    # vertical background: zero position, unit velocity at c, evaluated at a, rescaled by sqrt(a/c)
    out_P, out_Q = np.empty_like(ks), np.empty_like(ks)
    pos = ks > 0
    k = ks[pos]
    vP = c * math.pi / 2 * (jv(0, k * c) * yv(0, k * a) - yv(0, k * c) * jv(0, k * a))
    vQ = c * math.pi / 2 * (jv(1, k * c) * yv(1, k * a) - yv(1, k * c) * jv(1, k * a))
    out_P[pos], out_Q[pos] = np.abs(vP), np.abs(vQ)
    out_P[~pos] = abs(c * math.log(a / c))
    out_Q[~pos] = abs((a - c * c / a) / 2)
    s = math.sqrt(a / c)
    return q * s * out_P, q * s * out_Q


def class_matrix(nhat, k0, r, J, MP, MQ, Ln):
    """gamma modes r+k0 j (|j|<=J) -> (M_P (gamma n1)^, M_Q (gamma n2)^) at modes r+k0 m, |m|<=J+Ln."""
    js = np.arange(-J, J + 1)
    ms = np.arange(-J - Ln, J + Ln + 1)
    diff = ms[:, None] - js[None, :]
    inside = np.abs(diff) <= Ln
    rows = []
    for comp, M in ((0, MP), (1, MQ)):
        coef = np.where(inside, nhat[comp][np.clip(diff, -Ln, Ln) + Ln], 0.0)
        rows.append(M(r + k0 * ms)[:, None] * coef)
    return np.concatenate(rows, axis=0)


def kappa_free(bg, d, kind, K_list, Ln=48, n_theta=4096):
    th, n, umin, umax = normal_field(bg, d, n_theta)
    coeffs = np.fft.fft(n, axis=-1) / n_theta
    idx = np.arange(-Ln, Ln + 1)
    nhat = coeffs[:, idx % n_theta]
    tail = float(np.max(np.abs(coeffs[:, Ln + 1:n_theta - Ln])))
    MP = lambda ks: multipliers(bg, d, ks, kind)[0]
    MQ = lambda ks: multipliers(bg, d, ks, kind)[1]
    ladder = []
    for K in K_list:
        best = None
        for r in range(bg.k0):
            J = (K - r) // bg.k0 + 1
            A = class_matrix(nhat, bg.k0, r, J, MP, MQ, Ln)
            js = np.arange(-J, J + 1)
            keep = np.abs(r + bg.k0 * js) <= K
            s = np.linalg.svd(A[:, keep], compute_uv=False)
            if best is None or s[-1] < best[0]:
                best = (float(s[-1]), r)
        ladder.append({"K": K, "kappa_free": best[0], "class": best[1]})
    return {"normal_field_coefficient_tail_beyond_Ln": tail, "min_|U_th(c)|": umin, "max_|U_th(c)|": umax,
            "ladder": ladder, "_nhat": nhat}


def kappa_free_windows(bg, d, kind, nhat, carriers, Jw=96, Ln=48):
    out = []
    for kappa in carriers:
        MP = lambda ks: multipliers(bg, d, ks, kind)[0]
        MQ = lambda ks: multipliers(bg, d, ks, kind)[1]
        A = class_matrix(nhat, bg.k0, kappa, Jw, MP, MQ, Ln)
        s = np.linalg.svd(A, compute_uv=False)
        out.append({"carrier": int(kappa), "abs_sin_kappa_d": abs(math.sin(kappa * d)),
                    "window_kappa_free": float(s[-1])})
    return out


def frozen_propagator_bound(bg, d, kmax=20000):
    """sup over k and r in [0,d] of the weighted-energy norm of the 'vertical' frozen transfer."""
    a, c = bg.a, bg.a + d
    worst = 0.0
    ks = np.unique(np.concatenate([np.arange(0, 400), np.geomspace(400, kmax, 400).astype(int)]))
    for r in np.linspace(0, d, 41)[1:]:
        t = c - r
        for k in ks:
            q = max(1 / d, k)
            mats = []
            if k == 0:
                for v1, v1p, v2, v2p in ((1.0, 0.0, c * math.log(t / c), c / t),
                                         (t / (2 * c) + c / (2 * t), 1 / (2 * c) - c / (2 * t * t),
                                          (t - c * c / t) / 2, (1 + c * c / (t * t)) / 2)):
                    s = math.sqrt(t / c)
                    Z1, Z1p = s * v1, s * v1p + v1 / (2 * math.sqrt(t * c))
                    Z2, Z2p = s * v2, s * v2p + v2 / (2 * math.sqrt(t * c))
                    T = np.array([[Z1, Z2], [Z1p, Z2p]]) @ np.array([[1, 0], [-1 / (2 * c), 1]])
                    Wq = np.diag([q, 1.0])
                    mats.append(Wq @ T @ np.linalg.inv(Wq))
            for order in (0, 1):
                if k == 0:
                    continue
                kk = float(k)
                # solutions at time t of the rescaled equation with data at c: (z,z') = (1,0) and (0,1)
                def basis(nu):
                    J, Y = jv(nu, kk * c), yv(nu, kk * c)
                    Jp = kk * (jv(nu - 1, kk * c) - nu / (kk * c) * J)
                    Yp = kk * (yv(nu - 1, kk * c) - nu / (kk * c) * Y)
                    W = J * Yp - Y * Jp
                    Jt, Yt = jv(nu, kk * t), yv(nu, kk * t)
                    Jtp = kk * (jv(nu - 1, kk * t) - nu / (kk * t) * Jt)
                    Ytp = kk * (yv(nu - 1, kk * t) - nu / (kk * t) * Yt)
                    # unscaled v with v(c)=1,v'(c)=0 and v(c)=0,v'(c)=1
                    A1, B1 = Yp / W, -Jp / W
                    A2, B2 = -Y / W, J / W
                    v1, v1p = A1 * Jt + B1 * Yt, A1 * Jtp + B1 * Ytp
                    v2, v2p = A2 * Jt + B2 * Yt, A2 * Jtp + B2 * Ytp
                    s = math.sqrt(t / c)
                    # Z = sqrt(t/c) v ; Z' = sqrt(t/c) v' + v/(2 sqrt(t c)); data Z(c)=v(c), Z'(c)=v'(c)+v(c)/(2c)
                    Z1, Z1p = s * v1, s * v1p + v1 / (2 * math.sqrt(t * c))
                    Z2, Z2p = s * v2, s * v2p + v2 / (2 * math.sqrt(t * c))
                    # map from (Z(c), Z'(c)) : Z(c)=v(c), Z'(c)=v'(c)+v(c)/(2c)
                    T = np.array([[Z1, Z2], [Z1p, Z2p]]) @ np.array([[1, 0], [-1 / (2 * c), 1]])
                    return T
                T = basis(order)
                Wq = np.diag([q, 1.0])
                mats.append(Wq @ T @ np.linalg.inv(Wq))
            for M in mats:
                worst = max(worst, float(np.linalg.norm(M, 2)))
    return worst


def perturbation_constants(bg, d, n_t=201, n_theta=2048):
    a, c = bg.a, bg.a + d
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    D1 = 0.0
    D0_free, D0_vert = 0.0, 0.0
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    for t in np.linspace(a, c, n_t):
        F = bg.fields(t, th)
        eP = np.exp(F["P"])
        w_t, w_th = eP * F["Qt"], eP * F["Qth"]
        # dt w_t - dth w_th = e^P(-Q_t/t - P_t Q_t + P_th Q_th) by the Q equation
        dw = eP * (-F["Qt"] / t - F["Pt"] * F["Qt"] + F["Pth"] * F["Qth"])
        D1 = max(D1, float(2 * np.max(np.hypot(w_t, w_th))))
        Ut = np.stack([F["Pt"], eP * F["Qt"]], axis=-1)
        Uth = np.stack([F["Pth"], eP * F["Qth"]], axis=-1)
        I = np.eye(2)
        K = (-(np.sum(Ut ** 2, -1)[:, None, None] * I - Ut[:, :, None] * Ut[:, None, :])
             + (np.sum(Uth ** 2, -1)[:, None, None] * I - Uth[:, :, None] * Uth[:, None, :]))
        M0 = dw[:, None, None] * J - (w_t ** 2 - w_th ** 2)[:, None, None] * I + I / (4 * t * t) + K
        frozen_vert = np.diag([1 / (4 * t * t), 1 / (4 * t * t) - 1 / (t * t)])
        D0_free = max(D0_free, float(np.max(np.linalg.norm(M0, ord=2, axis=(1, 2)))))
        D0_vert = max(D0_vert, float(np.max(np.linalg.norm(M0 - frozen_vert, ord=2, axis=(1, 2)))))
    return {"D1": D1, "D0_free": D0_free, "D0_vertical": D0_vert}


def turning_bound(bg, d, n_theta=2 ** 16, refine=8):
    """Elementary lower bound kappa_free^2 >= (1 - s)/2, s = sup_th |<nu(th), nu(th+2d)>|.

    nu = U_th(c,th)/|U_th(c,th)| in frame components.  Proof: m_k >= |sin kd| for every k, so
    sum_i n_i m(D)^2 n_i >= (1/2)(u Y ubar + ubar Y u), Y = sin^2(dD), u = e^{i psi}; this equals
    (1/2)(1 - (C + C*)/2) with C f(th) = cos(Delta(th)) f(th+2d), Delta = psi(th+2d) - psi(th).
    The sup is taken on 2^16 angles of one period and refined by golden-section search near the top
    values; the reported margin uses the sampled derivative of the inner product.
    """
    c = bg.a + d
    period = 2 * np.pi / bg.k0

    def inner(th):
        F0 = bg.fields(c, th)
        F1 = bg.fields(c, th + 2 * d)
        u0 = np.stack([F0["Pth"], np.exp(F0["P"]) * F0["Qth"]])
        u1 = np.stack([F1["Pth"], np.exp(F1["P"]) * F1["Qth"]])
        return np.sum(u0 * u1, axis=0) / (np.linalg.norm(u0, axis=0) * np.linalg.norm(u1, axis=0))

    th = period * np.arange(n_theta) / n_theta
    vals = np.abs(inner(th))
    i = int(np.argmax(vals))
    lo, hi = th[i] - period / n_theta, th[i] + period / n_theta
    best = vals[i]
    for _ in range(refine):
        grid = np.linspace(lo, hi, 33)
        v = np.abs(inner(grid))
        j = int(np.argmax(v))
        best = max(best, float(v[j]))
        step = grid[1] - grid[0]
        lo, hi = grid[j] - step, grid[j] + step
    slope = float(np.max(np.abs(np.diff(np.concatenate([vals, vals[:1]])))) / (period / n_theta))
    s_upper = best + 0.5 * slope * period / n_theta
    return {"sup_abs_inner_nu_nu_shift_2d": float(best), "sup_upper_with_margin": float(s_upper),
            "kappa_free_lower_bound": float(math.sqrt(max(0.0, (1 - s_upper) / 2))),
            "argmax_theta": float(th[i])}


if __name__ == "__main__":
    quotient = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    eps = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
    t0 = time.time()
    bg = Ernst(eps=eps)
    d = golden_delay(quotient)
    consts = perturbation_constants(bg, d)
    Pi_vert = frozen_propagator_bound(bg, d)
    out = {"platform": platform.platform(), "eps": eps, "delay": d, "quotient": quotient,
           "perturbation_constants": consts, "frozen_propagator_bound_vertical": Pi_vert,
           "turning_bound": turning_bound(bg, d)}
    carriers = [q for q in convergent_denominators(quotient, 2_000_000) if q > 100]
    for kind, Pi, D0 in (("free", 2.0, consts["D0_free"]), ("vertical", Pi_vert, consts["D0_vertical"])):
        kf = kappa_free(bg, d, kind, [16, 64, 256, 1024, 4096])
        nhat = kf.pop("_nhat")
        kf["windows"] = kappa_free_windows(bg, d, kind, nhat, carriers)
        corr = Pi * (math.exp(Pi * d * (d * D0 + consts["D1"])) - 1)
        inf_all = min([x["kappa_free"] for x in kf["ladder"]] + [w["window_kappa_free"] for w in kf["windows"]])
        kf.update({"Pi": Pi, "D0": D0, "duhamel_correction": corr, "kappa_free_min_observed": inf_all,
                   "closes": bool(inf_all > corr)})
        out[kind] = kf
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
