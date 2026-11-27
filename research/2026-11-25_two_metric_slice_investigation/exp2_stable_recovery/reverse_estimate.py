"""All-mode check of the short-delay reverse estimate in Prop. irrational-metric (full_metric_holonomy.tex 211-293).

For each rotating-frame mode k, the time-rescaled exact linearized equation
  y'' + (k^2 + w(t)^2 + 1/(4t^2)) y - 2ik w(t) J y + K(t) y = 0,  w = k0 cosh R, K = diag(k0^2 sinh^2 R, -R_t^2)
is solved backward from y(c)=0, y'(c)=e_R and compared with the frozen operator (w -> w0 = w(c), K -> 0,
1/(4t^2) -> 0), whose solution is diag(sin((k+-w0)r)/(k+-w0)) in circular polarizations.
Measured (all divided by |g|=1, weighted by q_k = max(1/d,|k|)):
  free       = q_k |y_frozen(r=d)|            (proof claims >= sin(w0 d)/(1+w0 d) >= 3.685 d)
  correction = q_k |y_exact(a)-y_frozen(d)|   (proof claims <= 2(exp(2d(dD0+D1))-1) <= 0.4394 d)
  exact      = q_k |y_exact(a)|
Own fixed-step RK4, vectorized over modes, integrating the background in the same state; refinement by
halving the step.  Also returns the forward orbit-only and full-metric gains for every mode 0..K at d=0.02.
"""
import json
import math
import platform
import sys
import time

import numpy as np

A, K0, R0 = 1.6, 4, 0.32


def radial_rhs(t, R, Rt):
    return Rt, -Rt / t - K0 * K0 * math.sinh(R) * math.cosh(R)


def background_forward(a, c, n):
    h = (c - a) / n
    R, Rt, W = R0, 0.0, 0.0
    t = a
    sup = {"w": [], "R": [], "Rt": [], "t": []}

    def f(t, s):
        R, Rt, W = s
        dR, dRt = radial_rhs(t, R, Rt)
        return np.array([dR, dRt, K0 * math.cosh(R)])
    s = np.array([R, Rt, W])
    for _ in range(n):
        k1 = f(t, s)
        k2 = f(t + h / 2, s + h / 2 * k1)
        k3 = f(t + h / 2, s + h / 2 * k2)
        k4 = f(t + h, s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
        sup["w"].append(K0 * math.cosh(s[0]))
        sup["R"].append(s[0])
        sup["Rt"].append(s[1])
        sup["t"].append(t)
    return s, sup


def backward_modes(a, c, ks, n, Rc, Rtc):
    """RK4 from t=c to t=a (negative step) for the background and all modes at once."""
    ks = np.asarray(ks, float)
    h = -(c - a) / n
    y = np.zeros((ks.size, 2), complex)
    v = np.zeros((ks.size, 2), complex)
    v[:, 0] = 1.0  # y'(c) = e_R

    def f(t, R, Rt, y, v):
        w = K0 * math.cosh(R)
        sh = math.sinh(R)
        dR, dRt = radial_rhs(t, R, Rt)
        base = (ks**2 + w * w + 0.25 / t**2)[:, None]
        Jy = np.stack((-y[:, 1], y[:, 0]), axis=1)
        pot = np.array([(K0 * sh) ** 2, -Rt * Rt])[None, :]
        acc = -base * y + 2j * ks[:, None] * w * Jy - pot * y
        return dR, dRt, v, acc

    R, Rt, t = Rc, Rtc, c
    for _ in range(n):
        a1 = f(t, R, Rt, y, v)
        a2 = f(t + h / 2, R + h / 2 * a1[0], Rt + h / 2 * a1[1], y + h / 2 * a1[2], v + h / 2 * a1[3])
        a3 = f(t + h / 2, R + h / 2 * a2[0], Rt + h / 2 * a2[1], y + h / 2 * a2[2], v + h / 2 * a2[3])
        a4 = f(t + h, R + h * a3[0], Rt + h * a3[1], y + h * a3[2], v + h * a3[3])
        R += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        Rt += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
        y = y + h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
        v = v + h / 6 * (a1[3] + 2 * a2[3] + 2 * a3[3] + a4[3])
        t += h
    return y, R, Rt


def frozen(ks, d, w0):
    """Frozen backward solution at r=d from y(0)=0, y_r(0)=-e_R (sign irrelevant for norms)."""
    ks = np.asarray(ks, float)
    out = np.zeros((ks.size, 2), complex)
    for sgn in (1, -1):
        f = ks + sgn * w0
        s = np.where(np.abs(f) > 0, np.sin(f * d) / np.where(f == 0, 1, f), d)
        # circular polarization p = (1, -sgn*i)/sqrt2 has eigenvalue (k + sgn*w0)^2; e_R projects 1/sqrt2
        p = np.array([1, -1j * sgn]) / math.sqrt(2)
        out += -(s / math.sqrt(2))[:, None] * p[None, :]
    return out


def forward_gains(a, d, ks, n):
    """Orbit-only and full-metric normalized smallest singular values for all modes (own RK4)."""
    ks = np.asarray(ks, float)
    c = a + d
    h = d / n
    z = np.zeros((ks.size, 2, 2), complex)
    zt = np.zeros((ks.size, 2, 2), complex)
    zt[:, 0, 0] = zt[:, 1, 1] = 1.0

    def f(t, R, Rt, z, zt):
        w = K0 * math.cosh(R)
        sh = math.sinh(R)
        dR, dRt = radial_rhs(t, R, Rt)
        Jz = np.stack((-z[:, 1, :], z[:, 0, :]), axis=1)
        pot = np.array([(K0 * sh) ** 2, -Rt * Rt])[None, :, None]
        acc = -zt / t - (ks**2 + w * w)[:, None, None] * z + 2j * ks[:, None, None] * w * Jz - pot * z
        return dR, dRt, zt, acc

    R, Rt, t = R0, 0.0, a
    for _ in range(n):
        a1 = f(t, R, Rt, z, zt)
        a2 = f(t + h / 2, R + h / 2 * a1[0], Rt + h / 2 * a1[1], z + h / 2 * a1[2], zt + h / 2 * a1[3])
        a3 = f(t + h / 2, R + h / 2 * a2[0], Rt + h / 2 * a2[1], z + h / 2 * a2[2], zt + h / 2 * a2[3])
        a4 = f(t + h, R + h * a3[0], Rt + h * a3[1], z + h * a3[2], zt + h * a3[3])
        R += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        Rt += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
        z = z + h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
        zt = zt + h / 6 * (a1[3] + 2 * a2[3] + 2 * a3[3] + a4[3])
        t += h
    nw = math.sqrt(c / a)
    s_c, w_c = K0 * math.sinh(R), K0 * math.cosh(R)
    orbit = nw * np.sqrt(1 + ks**2)[:, None, None] * z
    row = -2 * nw * (s_c * zt[:, 1, :] + Rt * (1j * ks[:, None] * z[:, 0, :] - w_c * z[:, 1, :]))
    full = np.concatenate((orbit, row[:, None, :]), axis=1)
    so = np.linalg.svd(orbit, compute_uv=False)[:, -1]
    sf = np.linalg.svd(full, compute_uv=False)[:, -1]
    return so, sf


def run_delay(d, ks, steps_per_unit_phase):
    c = A + d
    kmax = max(ks)
    n = int(math.ceil(max(200, (kmax + 5) * d * steps_per_unit_phase)))
    s, sup = background_forward(A, c, 4000)
    Rc, Rtc, Wint = s
    w0 = K0 * math.cosh(Rc)
    ws = np.array(sup["w"])
    Rs, Rts, ts = np.array(sup["R"]), np.array(sup["Rt"]), np.array(sup["t"])
    D0 = float(np.max(np.abs(ws**2 - w0**2) + np.maximum((K0 * np.sinh(Rs)) ** 2, Rts**2) + 0.25 / ts**2))
    D1 = float(2 * np.max(np.abs(ws - w0)))
    y1, _, _ = backward_modes(A, c, ks, n, Rc, Rtc)
    y2, Ra, Rta = backward_modes(A, c, ks, 2 * n, Rc, Rtc)
    ks_arr = np.asarray(ks, float)
    q = np.maximum(1 / d, np.abs(ks_arr))
    yf = frozen(ks, d, w0)
    exact = q * np.linalg.norm(y2, axis=1)
    free = q * np.linalg.norm(yf, axis=1)
    corr = q * np.linalg.norm(y2 - yf, axis=1)
    integ_err = q * np.linalg.norm(y2 - y1, axis=1)
    free_bound = math.sin(w0 * d) / (1 + w0 * d)
    corr_bound = 2 * (math.exp(2 * d * (d * D0 + D1)) - 1)
    i_corr = int(np.argmax(corr))
    i_exact = int(np.argmin(exact))
    i_free = int(np.argmin(free))
    return {
        "delay": d, "rk4_steps": [n, 2 * n], "terminal_R": Rc, "terminal_R_t": Rtc,
        "w0": w0, "w0_times_d": w0 * d, "accumulated_connection": Wint,
        "D0_sup_on_interval": D0, "D1_sup_on_interval": D1, "D1_over_d": D1 / d,
        "free_bound_proof_sin(w0d)/(1+w0d)": free_bound, "free_bound_certified_3.685d": 3.685 * d,
        "correction_bound_proof_2(exp(2d(dD0+D1))-1)": corr_bound, "correction_bound_certified_0.4394d": 0.4394 * d,
        "min_free_measured": float(free[i_free]), "argmin_free_k": int(ks[i_free]),
        "max_correction_measured": float(corr[i_corr]), "argmax_correction_k": int(ks[i_corr]),
        "min_exact_measured": float(exact[i_exact]), "argmin_exact_k": int(ks[i_exact]),
        "exact_lower_bound_from_proof": free_bound - corr_bound,
        "margin_free_over_bound": float(free[i_free] / free_bound),
        "margin_correction_bound_over_measured": float(corr_bound / corr[i_corr]),
        "margin_min_exact_over_proof_lower_bound": float(exact[i_exact] / (free_bound - corr_bound)),
        "max_rk4_refinement_change_weighted": float(np.max(integ_err)),
        "violations_free": int(np.sum(free < free_bound * (1 - 1e-12))),
        "violations_correction": int(np.sum(corr > corr_bound)),
    }


if __name__ == "__main__":
    t0 = time.time()
    ks = list(range(0, 3001)) + [4096, 8192]
    out = {"platform": platform.platform(), "a": A, "k0": K0, "R_a": R0, "modes": "0..3000, 4096, 8192",
           "delays": []}
    for d in (0.0025, 0.005, 0.01, 0.015, 0.02):
        out["delays"].append(run_delay(d, ks, 40))
    ks2 = np.arange(0, 3001)
    so1, sf1 = forward_gains(A, 0.02, ks2, 3000)
    so2, sf2 = forward_gains(A, 0.02, ks2, 6000)
    out["forward_all_modes_d0.02"] = {
        "modes": "0..3000", "rk4_steps": [3000, 6000],
        "orbit_min": float(so2.min()), "orbit_argmin": int(ks2[np.argmin(so2)]),
        "full_min": float(sf2.min()), "full_argmin": int(ks2[np.argmin(sf2)]),
        "full_min_over_k_ge_129": float(sf2[129:].min()),
        "full_argmin_over_k_ge_129": int(ks2[129:][np.argmin(sf2[129:])]),
        "orbit_10_smallest": [[int(ks2[i]), float(so2[i]), float(sf2[i])] for i in np.argsort(so2)[:10]],
        "max_refinement_change_orbit": float(np.max(np.abs(so2 - so1))),
        "max_refinement_change_full": float(np.max(np.abs(sf2 - sf1))),
        "gain_at_1575": [float(so2[1575]), float(sf2[1575])],
    }
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout, indent=2)
    print()
