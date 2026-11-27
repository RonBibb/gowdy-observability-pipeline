"""Step-1 checks of the setting: background, constraint, linearization vs nonlinear differences.

Usage: python -B validate_setup.py <CI dir> > validate_setup.json
"""
import json
import math
import platform
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

from ernst_background import Ernst, golden_delay, first_node_gap
from linearized_observation import BlochGrid, evolve, observation_columns


def full_grid(n):
    return 2 * np.pi * np.arange(n) / n


def spectral(values, n):
    k = np.fft.rfftfreq(n, 1.0 / n)
    h = np.fft.rfft(values, axis=-1)
    return np.fft.irfft(1j * k * h, n=n, axis=-1), np.fft.irfft(-k * k * h, n=n, axis=-1)


def background_residual(bg, times, n=256, h=2e-4):
    th = full_grid(n)
    worst = {"P": 0.0, "Q": 0.0, "momentum_mean": 0.0, "Pt_vs_fd": 0.0, "Qt_vs_fd": 0.0}
    for t in times:
        F = [bg.fields(t + j * h, th) for j in (-2, -1, 0, 1, 2)]
        Ptt = (-F[4]["Pt"] + 8 * F[3]["Pt"] - 8 * F[1]["Pt"] + F[0]["Pt"]) / (12 * h)
        Qtt = (-F[4]["Qt"] + 8 * F[3]["Qt"] - 8 * F[1]["Qt"] + F[0]["Qt"]) / (12 * h)
        Pt_fd = (-F[4]["P"] + 8 * F[3]["P"] - 8 * F[1]["P"] + F[0]["P"]) / (12 * h)
        Qt_fd = (-F[4]["Q"] + 8 * F[3]["Q"] - 8 * F[1]["Q"] + F[0]["Q"]) / (12 * h)
        B = F[2]
        Pth, Pthth = spectral(B["P"], n)
        Qth, Qthth = spectral(B["Q"], n)
        resP = Ptt + B["Pt"] / t - Pthth - B["e2P"] * (B["Qt"] ** 2 - B["Qth"] ** 2)
        resQ = Qtt + B["Qt"] / t - Qthth + 2 * (B["Pt"] * B["Qt"] - B["Pth"] * B["Qth"])
        worst["P"] = max(worst["P"], float(np.max(abs(resP))))
        worst["Q"] = max(worst["Q"], float(np.max(abs(resQ))))
        worst["Pt_vs_fd"] = max(worst["Pt_vs_fd"], float(np.max(abs(Pt_fd - B["Pt"]))))
        worst["Qt_vs_fd"] = max(worst["Qt_vs_fd"], float(np.max(abs(Qt_fd - B["Qt"]))))
        worst["Pth_spectral_vs_formula"] = max(worst.get("Pth_spectral_vs_formula", 0.0),
                                               float(np.max(abs(Pth - B["Pth"]))))
        worst["Qth_spectral_vs_formula"] = max(worst.get("Qth_spectral_vs_formula", 0.0),
                                               float(np.max(abs(Qth - B["Qth"]))))
        mom = np.mean(B["Pt"] * B["Pth"] + B["e2P"] * B["Qt"] * B["Qth"])
        worst["momentum_mean"] = max(worst["momentum_mean"], float(abs(mom)))
    return worst


def compare_with_paper(bg, ci_dir):
    sys.path.insert(0, ci_dir)
    from check_nonlinear_sampling import Collision
    col = Collision(a=bg.a, mode=bg.k0, amplitude=bg.eps, P0=bg.P0, g=abs(bg.g), q=bg.q)
    th = full_grid(64)
    worst = 0.0
    for t in (bg.a, bg.a + 0.05, bg.a + 0.19, bg.a + 0.4):
        mine = bg.fields(t, th)
        theirs = col.exact_fields(t, th, math.copysign(1.0, bg.g))
        for i, key in enumerate(("P", "Pt", "Q", "Qt")):
            worst = max(worst, float(np.max(abs(mine[key] - theirs[i]))))
    return worst


# ---------------- independent nonlinear solver (full grid, real) ----------------
def nonlinear_observe(bg, n, delay, dPt, dQt, rtol):
    """Evolve P,Q and lambda with initial velocities perturbed; common initial anchor mean lam(a)=0."""
    th = full_grid(n)
    a, c = bg.a, bg.a + delay
    B = bg.fields(a, th)
    P0, Q0 = B["P"].copy(), B["Q"].copy()
    Pt0, Qt0 = B["Pt"] + dPt, B["Qt"] + dQt
    Pth0, _ = spectral(P0, n)
    Qth0, _ = spectral(Q0, n)
    lam_th0 = -2 * a * (Pt0 * Pth0 + np.exp(2 * P0) * Qt0 * Qth0)
    k = np.fft.rfftfreq(n, 1.0 / n)
    lh = np.fft.rfft(lam_th0)
    prim = np.zeros_like(lh)
    prim[1:] = lh[1:] / (1j * k[1:])
    lam0 = np.fft.irfft(prim, n=n)  # mean zero anchor (common to both histories)
    mean_lam_th0 = float(lh[0].real / n)

    def rhs(t, y):
        P, Pt, Q, Qt, lam = y.reshape(5, n)
        (Pth, Pthth), (Qth, Qthth) = spectral(P, n), spectral(Q, n)
        e2P = np.exp(2 * P)
        Ptt = Pthth - Pt / t + e2P * (Qt * Qt - Qth * Qth)
        Qtt = Qthth - Qt / t - 2 * (Pt * Qt - Pth * Qth)
        lam_t = -t * (Pt * Pt + Pth * Pth + e2P * (Qt * Qt + Qth * Qth))
        return np.stack([Pt, Ptt, Qt, Qtt, lam_t]).ravel()

    y0 = np.stack([P0, Pt0, Q0, Qt0, lam0]).ravel()
    sol = solve_ivp(rhs, (a, c), y0, method="DOP853", rtol=rtol, atol=rtol * 1e-2, t_eval=[c])
    P, Pt, Q, Qt, lam = sol.y[:, -1].reshape(5, n)
    Pth, _ = spectral(P, n)
    Qth, _ = spectral(Q, n)
    lam_th_c = -2 * c * (Pt * Pth + np.exp(2 * P) * Qt * Qth)
    lam_th_c_direct, _ = spectral(lam, n)
    return dict(P=P, Q=Q, lam=lam, lam_th_c=lam_th_c, lam_th_c_direct=lam_th_c_direct,
                lam_th_a=lam_th0, mean_lam_th_a=mean_lam_th0)


def fd_column(bg, n, delay, mode, comp, eta, rtol):
    th = full_grid(n)
    eminusPa = np.exp(-bg.fields(bg.a, th)["P"])
    out = {}
    for name, shape in (("cos", np.cos(mode * th)), ("sin", np.sin(mode * th))):
        pert = shape if comp == "P" else eminusPa * shape
        res = []
        for sgn in (1, -1):
            dPt = sgn * eta * pert if comp == "P" else 0 * th
            dQt = sgn * eta * pert if comp == "Q" else 0 * th
            res.append(nonlinear_observe(bg, n, delay, dPt, dQt, rtol))
        out[name] = {key: (res[0][key] - res[1][key]) / (2 * eta)
                     for key in ("P", "Q", "lam", "lam_th_c", "lam_th_c_direct", "lam_th_a")}
    # complex direction e^{ik th} = cos + i sin
    return {key: out["cos"][key] + 1j * out["sin"][key] for key in out["cos"]}


def linearization_check(bg, delay, modes, n_full=128, eta=1e-4, rtol=1e-12):
    a, c = bg.a, bg.a + delay
    th = full_grid(n_full)
    Pc = bg.fields(c, th)["P"]
    report = []
    for mode in modes:
        for comp in ("P", "Q"):
            fd = fd_column(bg, n_full, delay, mode, comp, eta, rtol)
            kappa = mode % bg.k0
            grid = BlochGrid(bg.k0, 48, kappa)
            Y0, YT, lam, labels, info = evolve(bg, grid, np.array([mode]), (comp,), delay, rtol)
            cols = observation_columns(bg, grid, Y0, YT, lam, delay, s=0)
            # compare coefficients at physical modes present on both grids
            fdhat = {key: np.fft.fft(val) / n_full for key, val in fd.items()}
            kfull = np.fft.fftfreq(n_full, 1.0 / n_full).round().astype(int)
            errs = {}
            scale = math.sqrt(c / a)
            kw = np.sqrt(1.0 + grid.k.astype(float) ** 2)
            for ch, fdkey, factor in (("OP", "P", scale), ("OQ", "Q", None),
                                      ("Rc", "lam_th_c", scale / (2 * c)), ("Ra", "lam_th_a", 1 / (2 * a))):
                lin = cols[ch][0]
                worst, ref = 0.0, 0.0
                for idx, kk in enumerate(grid.k):
                    if abs(kk) > n_full // 3:
                        continue
                    j = int(np.nonzero(kfull == kk)[0][0])
                    if ch == "OQ":
                        val = np.fft.fft(np.exp(Pc) * fd["Q"])[j] / n_full * scale * kw[idx]
                    elif ch == "OP":
                        val = fdhat["P"][j] * factor * kw[idx]
                    else:
                        val = fdhat[fdkey][j] * factor
                    worst = max(worst, abs(val - lin[idx]))
                    ref = max(ref, abs(lin[idx]))
                errs[ch] = {"max_abs_difference": float(worst), "max_abs_entry": float(ref)}
            # mean of lambda(c) relative to the common anchor
            lam_mean_fd = complex(np.mean(fd["lam"]))
            errs["Lam"] = {"linear": [float(cols["Lam"][0].real), float(cols["Lam"][0].imag)],
                           "finite_difference": [float((scale / (2 * c) * lam_mean_fd).real),
                                                 float((scale / (2 * c) * lam_mean_fd).imag)]}
            errs["lam_th_c_constraint_vs_direct"] = float(np.max(abs(fd["lam_th_c"] - fd["lam_th_c_direct"])))
            report.append({"mode": int(mode), "component": comp, "nfev": info["nfev"], "errors": errs})
    return report


if __name__ == "__main__":
    ci = sys.argv[1]
    t0 = time.time()
    bg = Ernst()
    d = golden_delay(16)
    out = {"platform": platform.platform(), "background": bg.__dict__, "delay": d,
           "delay_over_pi": d / math.pi, "first_node_gap": first_node_gap(bg)}
    times = [bg.a + x for x in (0.0, 0.03, 0.09, 0.15, d)]
    out["background_residual_branch_plus"] = background_residual(bg, times)
    out["background_residual_branch_minus"] = background_residual(bg.other_branch(), times)
    out["max_difference_from_paper_exact_fields"] = {
        "branch_plus": compare_with_paper(bg, ci), "branch_minus": compare_with_paper(bg.other_branch(), ci)}
    out["linearization_vs_nonlinear_central_differences"] = linearization_check(bg, d, (0, 1, 3, 4, 6))
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=2, default=float))
