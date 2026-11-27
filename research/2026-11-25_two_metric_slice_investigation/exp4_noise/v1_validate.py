"""Validation of the Experiment 4 numerics before any noise experiment.

1. Closed-form circular loop vs my nonlinear pseudo-spectral solver (coordinates, no rotating frame).
2. Frame identities: |e_R| = 1, U_theta = k0 sinh R J e_R, background lambda_theta = 0.
3. Generic tangent-linear Jacobian (coordinates) vs rotating-frame modal transfers: block-diagonality
   and agreement of the orbit and lambda_theta(c) blocks.
4. Momentum conservation: the k = 0 lambda_theta(c) row equals -2a k0 sinh R(a) e_phi.
5. Reproduction of the manuscript's sampled gains with my modal code; tolerance refinement.
"""
import json
import math
import platform
import sys
import time

import numpy as np

from gowdy_core import (CircularLoop, J, d_theta, energy_matrices, evolve, lambda_theta,
                        modal_rows, modal_transfers, smallest_singular, tangent_evolve,
                        tangent_lambda_theta, theta_grid)


def closed_form_check(bg, d, n):
    c = bg.a + d
    th = theta_grid(n)
    state, chi_a = bg.initial_state(th)
    t0 = time.time()
    terminal, nfev = evolve(state, bg.a, c, rtol=1e-13, atol=1e-15)
    wall = time.time() - t0
    sol = bg.radial(c)
    Rc, Rtc = sol(c)
    P, Pt, Q, Qt, chi, eRnorm = bg.fields(Rc, Rtc, th)
    exact = np.stack([P, Pt, Q, Qt])
    err = np.max(np.abs(terminal - exact), axis=1)
    spec = np.abs(np.fft.rfft(terminal, axis=-1)) / n
    tail = float(np.max(spec[:, n // 3:]))
    # frame identities at c
    eR = np.stack([np.cos(chi), np.sin(chi)])
    Ptheta, Qtheta = d_theta(np.stack([P, Q]), n)
    Utheta = np.stack([Ptheta, np.exp(P) * Qtheta])
    ephi = J @ eR
    frame_err = float(np.max(np.abs(Utheta - bg.k0 * math.sinh(Rc) * ephi)))
    lam = lambda_theta(exact, c)
    return {"delay": d, "grid": n, "terminal_radius": float(Rc), "terminal_radial_rate": float(Rtc),
            "max_abs_error_P_Pt_Q_Qt": [float(x) for x in err], "nfev": nfev, "wall_s": wall,
            "spectral_tail_max": tail, "eR_norm_minus_one": float(np.max(np.abs(eRnorm - 1))),
            "Utheta_vs_k0_sinhR_JeR": frame_err,
            "background_lambda_theta_max": float(np.max(np.abs(lam)))}


def rotating_basis(bg, K, th):
    """Input directions e_j cos(k th), e_j sin(k th) in the polar frame, as coordinate dP_t, dQ_t."""
    state, chi = bg.initial_state(th)
    P = state[0]
    labels, dirs = [], []
    for k in range(K + 1):
        for kind in ("cos", "sin"):
            if k == 0 and kind == "sin":
                continue
            wave = np.cos(k * th) if kind == "cos" else np.sin(k * th)
            for j in (0, 1):
                f_rot = np.zeros((2, len(th)))
                f_rot[j] = wave
                fP = np.cos(chi) * f_rot[0] - np.sin(chi) * f_rot[1]
                fQ = np.sin(chi) * f_rot[0] + np.cos(chi) * f_rot[1]
                dirs.append(np.stack([fP, np.exp(-P) * fQ]))
                labels.append((k, kind, j))
    return state, labels, np.array(dirs)


def tangent_vs_modal(bg, d, K, n):
    c = bg.a + d
    th = theta_grid(n)
    state, labels, dirs = rotating_basis(bg, K, th)
    t0 = time.time()
    back, tang = tangent_evolve(state, dirs, bg.a, c, rtol=1e-12, atol=1e-15)
    wall = time.time() - t0
    Rc, Rtc = bg.radial(c)(c)
    P, Pt, Q, Qt, chi, _ = bg.fields(Rc, Rtc, th)
    dP, dQ = tang[:, 0], tang[:, 2]
    w0, w1 = dP, np.exp(P) * dQ
    zR = np.cos(chi) * w0 + np.sin(chi) * w1
    zphi = -np.sin(chi) * w0 + np.cos(chi) * w1
    lam = tangent_lambda_theta(back, tang, c)
    spec = np.fft.rfft(np.stack([zR, zphi, lam], axis=1), axis=-1) / n   # (m, 3, n/2+1)
    ks = np.arange(K + 1)
    Z, Zt, Rc2, Rtc2, _ = modal_transfers(bg, c, ks, rtol=1e-13)
    _, lam_c, _ = modal_rows(bg, c, ks, Z, Zt, Rc2, Rtc2)
    worst_diag, worst_off, scale = 0.0, 0.0, 0.0
    for idx, (k, kind, j) in enumerate(labels):
        factor = 0.5 if kind == "cos" else 1 / (2j)
        if k == 0:
            factor = 1.0
        expected = np.zeros((3, n // 2 + 1), dtype=complex)
        expected[0, k] = factor * Z[k, 0, j]
        expected[1, k] = factor * Z[k, 1, j]
        expected[2, k] = factor * lam_c[k, j]
        diff = spec[idx] - expected
        worst_diag = max(worst_diag, float(np.max(np.abs(diff[:, k]))))
        mask = np.ones(n // 2 + 1, bool)
        mask[k] = False
        worst_off = max(worst_off, float(np.max(np.abs(diff[:, mask]))))
        scale = max(scale, float(np.max(np.abs(expected))))
    return {"delay": d, "bandwidth": K, "grid": n, "wall_s": wall,
            "max_abs_diag_difference": worst_diag, "max_abs_offdiag_leak": worst_off,
            "max_abs_block_entry": scale,
            "terminal_radius_modal_vs_radial": abs(Rc2 - Rc)}


def momentum_row(bg, d):
    c = bg.a + d
    Z, Zt, Rc, Rtc, _ = modal_transfers(bg, c, [0], rtol=1e-13)
    _, lam_c, lam_a = modal_rows(bg, c, [0], Z, Zt, Rc, Rtc)
    return {"delay": d, "lambda_theta_c_row_k0": [str(x) for x in lam_c[0]],
            "conserved_value": float(lam_a[0, 1].real),
            "abs_difference": float(np.max(np.abs(lam_c[0] - lam_a[0])))}


def manuscript_gains(bg, d, modes, rtol):
    c = bg.a + d
    ks = np.array(modes)
    Z, Zt, Rc, Rtc, nfev = modal_transfers(bg, c, ks, rtol=rtol)
    _, lam_c, lam_a = modal_rows(bg, c, ks, Z, Zt, Rc, Rtc)
    E = energy_matrices(bg, c, ks, Z, lam_c, lam_a)
    return {arm: [float(x) for x in smallest_singular(E[arm])] for arm in E}, nfev


if __name__ == "__main__":
    out = {"platform": platform.platform(), "python": sys.version.split()[0],
           "numpy": np.__version__}
    bg = CircularLoop()
    out["background"] = bg.describe()
    out["closed_form"] = [closed_form_check(bg, d, n) for d, n in
                          ((0.02, 128), (0.02, 256), (0.2, 256), (0.77, 256), (0.77, 512))]
    out["tangent_vs_modal"] = [tangent_vs_modal(bg, d, 24, 256) for d in (0.02, 0.2, 0.77)]
    out["momentum_k0_row"] = [momentum_row(bg, d) for d in (0.02, 0.77)]
    paper = {}
    for d, modes in ((0.02, [0, 1, 4, 153, 467, 624, 1575, 2352]),
                     (math.pi * math.sqrt(2) / 24, [140, 471, 683, 1625, 3356])):
        rec = {}
        for rtol in (1e-11, 1e-12, 1e-13):
            g, nfev = manuscript_gains(bg, d, modes, rtol)
            rec[f"rtol_{rtol:.0e}"] = {"gains": g, "nfev": nfev}
        paper[f"delay_{d:.12g}"] = {"modes": modes, **rec}
    out["manuscript_gain_reproduction"] = paper
    # Long-delay control of the manuscript: a = 4.0, both full metrics (orbit + lambda(a) + lambda(c)).
    ctrl = CircularLoop(a=4.0, k0=4, R0=0.32, Rt0=0.0)
    from scipy.optimize import brentq
    dres = brentq(lambda dd: ctrl.connection_angle(ctrl.a + dd)[0] - math.pi, 0.6, math.pi / 4,
                  xtol=1e-15)
    g, _ = manuscript_gains(ctrl, dres, [86, 217, 434, 954, 1691, 3382], 1e-12)
    out["long_delay_control_a4"] = {"resonant_delay": dres, "gains": g,
                                    "connection_angle": ctrl.connection_angle(ctrl.a + dres)[0]}
    print(json.dumps(out, indent=2))
