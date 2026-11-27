"""Route M2, prediction (c): the terminal tangent U_theta(c) of the two-harmonic background.

usage: python -B m2_terminal.py OUT_JSON OUT_CSV
Background alone (P, P_t, Q, Q_t on n = 64 points, spectral in theta, DOP853 rtol 1e-13, atol 1e-15) from a = 2 to
c = 2 + pi/4 and 2 + pi/2, for eps in {1e-2, 3e-4, 1e-4} and eta/eps on [0, 1.5] (step 0.01) plus the sweep points.
Reported at c: m = min_theta |U_theta(c)| in the frame (P_th, e^P Q_th) (spectral interpolant, 8192 points, then a
bounded refinement), its location, the transverse slope max_theta e^P |Q_th(c)|, the propagated constraint
mean lambda_theta(c), and the leading-order prediction from p_k'' + p_k'/t + k^2 p_k = 0, p_k(2) = 1, p_k'(2) = 0:
P_th(c) ~ -eps p1(c) sin th - 2 eta p2(c) sin 2th, Q_th(c) ~ eps cos th cos d + 2 eta cos 2th cos 2d, with the
cancellation ratio r* = |p1(c)| / (2 sqrt2 |p2(c)|) at d = pi/2.
Also the ratio r_min where m(eta)/eta is smallest (bounded scalar minimization on the bracket of the grid minimum).
"""
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

A0, PH = 2.0, 0.2
N = 64
TH = 2 * np.pi * np.arange(N) / N
KB = np.fft.fftfreq(N, 1.0 / N)
IK = 1j * KB
IK[N // 2] = 0.0
MK2 = -KB ** 2


def rhs(t, y):
    P, Pt, Q, Qt = y.reshape(4, N)
    S = np.fft.fft(np.stack([P, Q]), axis=-1)
    Pth, Qth = np.real(np.fft.ifft(IK * S, axis=-1))
    Pxx, Qxx = np.real(np.fft.ifft(MK2 * S, axis=-1))
    E = np.exp(2 * P)
    return np.concatenate([Pt, -Pt / t + Pxx + E * (Qt * Qt - Qth * Qth), Qt, -Qt / t + Qxx - 2 * (Pt * Qt - Pth * Qth)])


def evolve(eps, eta, cs):
    P = PH + eps * np.cos(TH) + eta * np.cos(2 * TH)
    Q = eps * np.sin(TH) + eta * np.sin(2 * TH)
    y0 = np.concatenate([P, np.full(N, -0.25), Q, np.zeros(N)])
    sol = solve_ivp(rhs, (A0, max(cs)), y0, method="DOP853", rtol=1e-13, atol=1e-15, t_eval=sorted(cs))
    assert sol.success
    return {c: sol.y[:, i].reshape(4, N) for i, c in enumerate(sorted(cs))}


def trig_eval(F, th):
    """Evaluate the real trigonometric interpolant with rfft coefficients F (length N/2+1) at angles th."""
    k = np.arange(len(F))
    w = np.full(len(F), 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    return np.real(np.exp(1j * np.outer(th, k)) @ (w * F)) / N


def tangent_stats(state, c):
    P, Pt, Q, Qt = state
    S = np.fft.fft(np.stack([P, Q]), axis=-1)
    Pth, Qth = np.real(np.fft.ifft(IK * S, axis=-1))
    lam_th = -2 * c * (Pt * Pth + np.exp(2 * P) * Qt * Qth)
    FP, FPth, FQth = np.fft.rfft(P), np.fft.rfft(Pth), np.fft.rfft(Qth)

    def U(th):
        th = np.atleast_1d(th)
        return np.sqrt(trig_eval(FPth, th) ** 2 + np.exp(2 * trig_eval(FP, th)) * trig_eval(FQth, th) ** 2)
    nf = 8192
    thf = 2 * np.pi * np.arange(nf) / nf
    Uf = U(thf)
    i = int(np.argmin(Uf))
    h = 2 * np.pi / nf
    r = minimize_scalar(lambda x: float(U(x)[0]), bounds=(thf[i] - h, thf[i] + h), method="bounded",
                        options={"xatol": 1e-12})
    trans = np.exp(trig_eval(FP, thf)) * np.abs(trig_eval(FQth, thf))
    return {"min_abs_U_theta": float(min(r.fun, Uf[i])), "argmin_theta": float(r.x % (2 * np.pi)),
            "max_abs_U_theta": float(Uf.max()), "max_transverse_slope": float(trans.max()),
            "min_transverse_slope": float(trans.min()),
            "mean_lambda_theta": float(np.mean(lam_th)), "scale_lambda_theta": float(np.max(np.abs(lam_th)))}


def pk(k, c):
    sol = solve_ivp(lambda t, y: [y[1], -y[1] / t - k * k * y[0]], (A0, c), [1.0, 0.0], method="DOP853",
                    rtol=1e-13, atol=1e-15, t_eval=[c])
    return float(sol.y[0, -1]), float(sol.y[1, -1])


def lead_min(eps, eta, d, p1, p2, Phc):
    th = 2 * np.pi * np.arange(1 << 16) / (1 << 16)
    Pth = -eps * p1 * np.sin(th) - 2 * eta * p2 * np.sin(2 * th)
    Qth = eps * np.cos(th) * math.cos(d) + 2 * eta * np.cos(2 * th) * math.cos(2 * d)
    return float(np.min(np.sqrt(Pth ** 2 + math.exp(2 * Phc) * Qth ** 2)))


def main(out_json, out_csv):
    t0 = time.time()
    ds = {"quarter": math.pi / 4, "half": math.pi / 2}
    cs = {k: A0 + v for k, v in ds.items()}
    lead = {}
    for name, c in cs.items():
        p1, dp1 = pk(1, c)
        p2, dp2 = pk(2, c)
        lead[name] = {"c": c, "p1": p1, "p1'": dp1, "p2": p2, "p2'": dp2, "P_h(c)": PH - 0.5 * math.log(c / A0)}
    p1, p2 = lead["half"]["p1"], lead["half"]["p2"]
    rstar = abs(p1) / (2 * math.sqrt(2) * abs(p2))
    lead["half"]["r_star"] = rstar
    sweep = [0, 0.01, 0.03, 0.1, 0.3, 1]
    grid = sorted(set([round(0.01 * i, 10) for i in range(151)] + sweep + [round(rstar, 10)]))
    rec = {"N": N, "rtol": 1e-13, "leading_order": lead, "rows": []}
    rows_csv = ["eps,eta_over_eps,d,min_abs_U_theta,argmin_theta,min_over_eps2,min_over_eta,lead_min,"
                "max_transverse_slope,mean_lambda_theta"]
    for eps in (1e-2, 3e-4, 1e-4):
        for R in grid:
            st = evolve(eps, R * eps, list(cs.values()))
            row = {"eps": eps, "eta_over_eps": R}
            for name, c in cs.items():
                s = tangent_stats(st[c], c)
                L = lead[name]
                s["lead_min"] = lead_min(eps, R * eps, ds[name], L["p1"], L["p2"], L["P_h(c)"])
                row[name] = s
                rows_csv.append(f"{eps},{R},{ds[name]},{s['min_abs_U_theta']:.12e},{s['argmin_theta']:.10f},"
                                f"{s['min_abs_U_theta'] / eps ** 2:.8e},"
                                f"{(s['min_abs_U_theta'] / (R * eps)) if R > 0 else float('nan'):.8e},"
                                f"{s['lead_min']:.12e},{s['max_transverse_slope']:.12e},{s['mean_lambda_theta']:.3e}")
            rec["rows"].append(row)
        # locate the ratio minimizing m(eta)/eta at d = pi/2
        rr = [r for r in rec["rows"] if r["eps"] == eps and r["eta_over_eps"] > 0]
        j = int(np.argmin([r["half"]["min_abs_U_theta"] / (r["eta_over_eps"] * eps) for r in rr]))
        lo = rr[max(j - 1, 0)]["eta_over_eps"]
        hi = rr[min(j + 1, len(rr) - 1)]["eta_over_eps"]

        def f(R):
            st = evolve(eps, R * eps, [cs["half"]])
            return tangent_stats(st[cs["half"]], cs["half"])["min_abs_U_theta"] / (R * eps)
        res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
        st = evolve(eps, res.x * eps, [cs["half"]])
        rec.setdefault("cancellation", {})[str(eps)] = {
            "r_min": float(res.x), "min_over_eta_at_r_min": float(res.fun),
            "min_abs_U_theta_at_r_min": float(res.fun * res.x * eps),
            "min_over_eps2_at_r_min": float(res.fun * res.x / eps),
            "argmin_theta_at_r_min": tangent_stats(st[cs["half"]], cs["half"])["argmin_theta"],
            "r_star_leading": rstar, "bracket": [lo, hi]}
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out_json, "w"), indent=1)
    open(out_csv, "w").write("\n".join(rows_csv) + "\n")
    print(json.dumps({"leading": lead, "cancellation": rec["cancellation"], "wall_s": rec["wall_s"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
