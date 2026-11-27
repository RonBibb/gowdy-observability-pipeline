"""Route M2: high-frequency window probes of configuration D on the two-harmonic background.

usage: python -B m2_window.py EPS J n OUT_JSON KAPPAS R1,R2,...   (KAPPAS comma list of carriers; R = eta/eps)
The window version of v2 route 3-4's R1Tangent (kappa > 0: perturbation e^{i kappa th} u(th), u carrying the
sidebands j in [-J, J]; derivatives act as i(kappa + k)), with the second harmonic in the background as in
m2_tangent.py. For kappa > J + 4 the constraint row and the mean row Lc couple to nothing resolvable (the mean
coupling of carrier k falls like eps^|k|), so the window gain is the smallest singular value of
(OP, OQ, Rc, Ra) on the 2(2J+1) window modes. A window gain is the minimum over that subspace only, hence an upper
bound for the full minimum; it measures the families whose packets sit near frequency kappa with angular width
about pi/J. Outputs at d = pi/4 and pi/2 from one integration; rtol 1e-11 (wave 2's probe setting).
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

A0 = 2.0
DELAYS = {"quarter": math.pi / 4, "half": math.pi / 2}


class M2Window:
    def __init__(self, eps, eta, kappa, J, n, a=2.0, Ph=0.2, vstar=0.5):
        self.eps, self.eta, self.kappa, self.J, self.n, self.a = float(eps), float(eta), int(kappa), int(J), int(n), a
        th = 2 * math.pi * np.arange(n) / n
        kb = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
        self.kb = kb
        self.ikB = 1j * kb.astype(float)
        self.ikB[n // 2] = 0.0
        self.mk2B = -(kb.astype(float) ** 2)
        self.kU = kappa + kb
        self.ikU = 1j * self.kU.astype(float)
        self.mk2U = -(self.kU.astype(float) ** 2)
        self.labels = [(c, kappa + j) for c in ("P", "Q") for j in range(-J, J + 1)]
        m = len(self.labels)
        self.m = m
        P = Ph + eps * np.cos(th) + eta * np.cos(2 * th)
        Q = eps * np.sin(th) + eta * np.sin(2 * th)
        self.B0 = np.stack([P, np.full(n, -vstar / a), Q, np.zeros(n)])
        U = np.zeros((4, m, n), dtype=complex)
        for i, (c, k) in enumerate(self.labels):
            env = np.exp(1j * (k - kappa) * th)
            if c == "P":
                U[1, i] = env
            else:
                U[3, i] = np.exp(-P) * env
        Pth = np.real(np.fft.ifft(self.ikB * np.fft.fft(P)))
        Qth = np.real(np.fft.ifft(self.ikB * np.fft.fft(Q)))
        dlth_a = -2 * a * (U[1] * Pth + np.exp(P) * (np.exp(P) * U[3]) * Qth)
        self.Ra = np.fft.fft(dlth_a, axis=-1) / n
        self.y0 = np.concatenate([self.B0.astype(complex).ravel(), U.ravel()])
        self.nfev = 0

    def rhs(self, t, y):
        self.nfev += 1
        n, m = self.n, self.m
        B = y[:4 * n].real.reshape(4, n)
        U = y[4 * n:].reshape(4, m, n)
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
        return np.concatenate([dB.astype(complex).ravel(), np.stack([pt, ptt, qt, qtt]).ravel()])

    def observe(self, c, y):
        n, m = self.n, self.m
        B = y[:4 * n].real.reshape(4, n)
        U = y[4 * n:].reshape(4, m, n)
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
        rows = {"OP": wk * co(p), "OQ": wk * co(np.exp(P) * q), "Rc": co(dlth), "Ra": self.Ra}
        edge = np.argsort(-np.abs(self.kb))[:4]
        tail = float(max(np.max(np.abs(rows[ch][:, edge])) for ch in ("OP", "OQ", "Rc")))
        return rows, tail


def fam(prob, x):
    w = np.abs(x) ** 2
    w = w / w.sum()
    out = {}
    for comp in ("P", "Q"):
        for par in ("even", "odd"):
            out[f"{comp}_{par}"] = float(sum(w[i] for i, (c, k) in enumerate(prob.labels)
                                             if c == comp and ((k % 2 == 0) == (par == "even"))))
    nf = 512
    thf = 2 * math.pi * np.arange(nf) / nf
    E = np.exp(1j * np.outer(np.array([k - prob.kappa for _, k in prob.labels]), thf))
    f = x[:, None] * E
    isP = np.array([c == "P" for c, _ in prob.labels])
    dens = np.abs(f[isP].sum(axis=0)) ** 2 + np.abs(f[~isP].sum(axis=0)) ** 2
    dens = dens / dens.sum()

    def near(points, r=0.25):
        dist = np.min([np.abs(np.angle(np.exp(1j * (thf - p0)))) for p0 in points], axis=0)
        return float(dens[dist <= r].sum())
    out["near_pm_pi_over_2"] = near([math.pi / 2, -math.pi / 2])
    out["near_pi_over_4_mod_pi_over_2"] = near([math.pi / 4, 3 * math.pi / 4, -math.pi / 4, -3 * math.pi / 4])
    out["near_0_pi"] = near([0.0, math.pi])
    out["peak_theta"] = float(thf[int(np.argmax(dens))])
    return out


def main(eps, J, n, out, kappas, ratios):
    t0 = time.time()
    rec = {"eps": eps, "J": J, "n": n, "rtol": 1e-11, "atol": 1e-13, "runs": []}
    if os.path.exists(out):
        rec["runs"] = json.load(open(out))["runs"]
    done = {(r["kappa"], round(r["eta_over_eps"], 12)) for r in rec["runs"]}
    stop_at = float(os.environ.get("M2_STOP_AT_EPOCH", "inf"))
    last = 0.0
    for kap in kappas:
        for R in ratios:
            if (kap, round(R, 12)) in done:
                continue
            if time.time() + 1.2 * last > stop_at:
                print(json.dumps({"stopped_before": [kap, R]}), flush=True)
                json.dump(rec, open(out, "w"), indent=1)
                return
            t1 = time.time()
            prob = M2Window(eps, R * eps, kap, J, n)
            run = {"kappa": kap, "eta_over_eps": R, "out": {}}
            tt, y = A0, prob.y0.copy()
            for name in sorted(DELAYS, key=DELAYS.get):
                c = A0 + DELAYS[name]
                sol = solve_ivp(prob.rhs, (tt, c), y, method="DOP853", rtol=1e-11, atol=1e-13, t_eval=[c])
                assert sol.success
                y, tt = sol.y[:, -1], c
                rows, tail = prob.observe(c, y)
                M = np.concatenate([rows[ch].T for ch in ("OP", "OQ", "Rc", "Ra")], axis=0)
                _, s, Vh = np.linalg.svd(M, full_matrices=False)
                x = Vh[-1].conj()
                run["out"][name] = {"D": [float(v) for v in s[-3:][::-1]], "D_over_eps": float(s[-1] / eps),
                                    "tail": tail, "family": fam(prob, x)}
            run["wall_s"] = time.time() - t1
            last = run["wall_s"]
            rec["runs"].append(run)
            json.dump(rec, open(out + ".tmp", "w"), indent=1)
            os.replace(out + ".tmp", out)
            print(json.dumps({"kappa": kap, "R": R, "half_D_over_eps": run["out"]["half"]["D_over_eps"],
                              "quarter_D_over_eps": run["out"]["quarter"]["D_over_eps"],
                              "half_family_Qe": round(run["out"]["half"]["family"]["Q_even"], 3),
                              "wall_s": round(run["wall_s"], 1)}), flush=True)
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(float(a[1]), int(a[2]), int(a[3]), a[4], [int(k) for k in a[5].split(",")], [float(r) for r in a[6].split(",")])
