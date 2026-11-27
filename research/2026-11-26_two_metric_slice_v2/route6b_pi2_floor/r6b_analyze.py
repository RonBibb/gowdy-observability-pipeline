"""Route 6B analysis of the expanded configuration-D map at one delay.

usage: python -B r6b_analyze.py EXP.npz OUT_PREFIX [mode ...]
  modes: gains, p1, directions, singlemode, symbol
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
import r6b_real as RB                              # noqa: E402

A0 = 2.0
E15 = math.exp(0.2)
W4 = {  # wave 4 configuration-D gains at d = pi/2 (route34 wave4 local_/floor_/zero_ files), keyed (eps, K)
    (1e-4, 64): 2.0739628875953614e-05, (1e-4, 128): 8.658813719214347e-06,
    (3e-4, 64): 4.279007870592099e-05, (3e-4, 128): 1.3631885671430008e-05,
    (0.003, 16): 0.0008805976032323961, (0.003, 32): 0.00026332179913447106, (0.003, 64): 8.862571602952343e-05,
    (0.003, 128): 5.7208511181441054e-05,
    (0.01, 16): 0.0014305782745244128, (0.01, 32): 0.0007025240529935534, (0.01, 64): 0.0006037381062138598,
    (0.01, 128): 0.0005941619858735614,
    (0.03, 16): 0.005671038124101278, (0.03, 32): 0.005275668791613153, (0.03, 64): 0.0052170714464518176,
    (0.03, 128): 0.005194776874216203,
}


class Expanded:
    def __init__(self, path):
        z = np.load(path)
        self.R = [z["R0"], z["R1"], z["R2"]]
        self.K, self.M, self.d = int(z["K"]), int(z["M"]), float(z["d"])
        t0 = time.time()
        self.Rr, self.imag, self.lin, self.lout = RB.to_real(self.R, self.K, self.M)
        self.t_real = time.time() - t0
        self.lin_k = np.array([l[3] for l in self.lin])
        self.lin_sec = np.array([l[0] for l in self.lin])
        self.lout_m = np.array([l[2] for l in self.lout])
        nm = 2 * self.M + 1
        self.ra0_row = [i for i, l in enumerate(self.lout) if l[0] == "Ra" and l[1] == "cos" and l[2] == 0][0]

    def sector_cols(self, sec, K):
        return np.nonzero((self.lin_sec == sec) & (self.lin_k <= K))[0]

    def matrix(self, eps, sec, K, order=2):
        cols = self.sector_cols(sec, K)
        A = self.Rr[0][:, cols].copy()
        if order >= 1:
            A += eps * self.Rr[1][:, cols]
        if order >= 2:
            A += eps ** 2 * self.Rr[2][:, cols]
        rows = np.nonzero(self.lout_m <= K + 2)[0]
        return A[rows], cols, rows

    def gain(self, eps, K, order=2, want_vector=False, count=3):
        res = {}
        for sec in ("E", "O"):
            A, cols, rows = self.matrix(eps, sec, K, order)
            N = None
            if sec == "O" and eps != 0:
                ra0 = list(rows).index(self.ra0_row)
                dv = A[ra0]
                if np.linalg.norm(dv) > 1e-300:
                    Qm, _ = np.linalg.qr(np.concatenate([dv[:, None] / np.linalg.norm(dv), np.eye(len(dv))], axis=1))
                    N = Qm[:, 1:len(dv)]
            Mx = A @ N if N is not None else A
            if want_vector:
                _, s, Vh = np.linalg.svd(Mx, full_matrices=False)
                v = Vh[-1]
                x = N @ v if N is not None else v
                res[sec] = (s[::-1][:count], x, cols)
            else:
                s = np.linalg.svd(Mx, compute_uv=False)
                res[sec] = (s[::-1][:count], None, cols)
        return res


def real_to_complex(ex, x, cols):
    """Real-basis coefficient vector (sector columns) -> complex Fourier coefficients of f_P, f_Q (|k| <= K)."""
    K = ex.K
    Uin, _ = RB.in_basis(K)
    z = Uin[:, cols] @ x
    return z[:2 * K + 1], z[2 * K + 1:]


def describe(ex, fP, fQ, K):
    ks = np.arange(-K, K + 1)
    wP, wQ = np.abs(fP) ** 2, np.abs(fQ) ** 2
    tot = wP.sum() + wQ.sum()
    ev = (ks % 2 == 0)
    th = np.linspace(-math.pi, math.pi, 8192, endpoint=False)
    E = np.exp(1j * np.outer(th, ks))
    gQ = E @ fQ
    gP = E @ fP
    dens = np.abs(gQ) ** 2 + np.abs(gP) ** 2
    dist = np.minimum(np.abs(np.abs(th) - math.pi / 2), 10)
    conc = {str(w): float(dens[dist < w].sum() / dens.sum()) for w in (0.02, 0.05, 0.1, 0.2, 0.4)}
    return {"norm2": float(tot), "frac_Q_even": float(wQ[ev].sum() / tot), "frac_Q_odd": float(wQ[~ev].sum() / tot),
            "frac_P_even": float(wP[ev].sum() / tot), "frac_P_odd": float(wP[~ev].sum() / tot),
            "mean_abs_k_Q": float((np.abs(ks) * wQ).sum() / wQ.sum()), "rms_k": float(np.sqrt(((ks ** 2) * (wP + wQ)).sum() / tot)),
            "frac_top_quarter_band": float((wP + wQ)[np.abs(ks) > 0.75 * K].sum() / tot),
            "angular_mass_within_w_of_pm_pi2": conc}


def run_gains(ex, prefix, eps_list, K_list):
    out = []
    for eps in eps_list:
        for K in K_list:
            if K > ex.K:
                continue
            t0 = time.time()
            r = ex.gain(eps, K)
            sE, sO = r["E"][0], r["O"][0]
            g = min(sE[0], sO[0])
            rec = {"eps": eps, "K": K, "gain": float(g), "gain_over_eps": float(g / eps) if eps else None,
                   "gain_over_eps2": float(g / eps ** 2) if eps else None, "sector_E": [float(v) for v in sE],
                   "sector_O": [float(v) for v in sO], "wall_s": round(time.time() - t0, 2)}
            if (eps, K) in W4 and abs(ex.d - math.pi / 2) < 1e-12:
                rec["wave4"] = W4[(eps, K)]
                rec["rel_diff_vs_wave4"] = float(g / W4[(eps, K)] - 1)
            out.append(rec)
            print(json.dumps(rec), flush=True)
    return out


def run_p1(ex, K_list, eps=1e-8):
    out = []
    for K in K_list:
        if K > ex.K:
            continue
        r = ex.gain(eps, K, order=1)
        g = min(r["E"][0][0], r["O"][0][0])
        pred = 2 * A0 * E15 * math.sin(math.pi / (K + 2))
        out.append({"K": K, "eps": eps, "gain_over_eps": float(g / eps), "pred_2a_e^{1/5}_sin(pi/(K+2))": pred,
                    "rel_diff": float(g / eps / pred - 1)})
        print(json.dumps(out[-1]), flush=True)
    return out


def run_directions(ex, cases):
    out = []
    for eps, K in cases:
        if K > ex.K:
            continue
        r = ex.gain(eps, K, want_vector=True)
        best = min(("E", "O"), key=lambda s: r[s][0][0])
        recs = {}
        for sec in ("E", "O"):
            s, x, cols = r[sec]
            fP, fQ = real_to_complex(ex, x, cols)
            nrm = math.sqrt(float(np.sum(np.abs(fP) ** 2) + np.sum(np.abs(fQ) ** 2)))
            fP, fQ = fP / nrm, fQ / nrm
            recs[sec] = {"gain": float(s[0]), "next": [float(v) for v in s[1:]],
                         "fP_fourier": {"k": list(range(-ex.K, ex.K + 1)), "re": fP.real.tolist(), "im": fP.imag.tolist()},
                         "fQ_fourier": {"k": list(range(-ex.K, ex.K + 1)), "re": fQ.real.tolist(), "im": fQ.imag.tolist()},
                         "describe": describe(ex, fP, fQ, ex.K)}
        out.append({"eps": eps, "K": K, "d": ex.d, "weakest_sector": best, "sectors": recs})
        print(json.dumps({"eps": eps, "K": K, "best": best, "gainE": recs["E"]["gain"], "gainO": recs["O"]["gain"],
                          "descE": recs["E"]["describe"]}), flush=True)
    return out


def run_singlemode(ex, eps_list, ms):
    """Kernel modes cos 2m th / sin 2m th (Q channel) plus optimal corrections on every non-kernel mode."""
    out = []
    K = ex.K
    for eps in eps_list:
        for m in ms:
            if 2 * m > K:
                continue
            rec = {"eps": eps, "m": m}
            for sec, kind in (("O", "cos"), ("E", "sin")):
                A, cols, rows = ex.matrix(eps, sec, K)
                keep = [i for i, c in enumerate(cols) if not (ex.lin[c][1] == "Q" and ex.lin[c][3] % 2 == 0 and
                                                              ex.lin[c][3] != 0 and ex.lin[c][3] != 2 * m)]
                tgt = [i for i, c in enumerate(cols) if ex.lin[c][1] == "Q" and ex.lin[c][3] == 2 * m]
                Ak = A[:, keep]
                # gain of e (unit kernel mode) + corrections: min over corrections c of |A e + A_c c| (norm of e + c ~ 1)
                corr = [i for i in keep if i not in tgt]
                Ac = A[:, corr]
                b = A[:, tgt[0]]
                coef, *_ = np.linalg.lstsq(Ac, -b, rcond=None)
                resid = b + Ac @ coef
                rec[f"{kind}_2m_gain_with_corrections"] = float(np.linalg.norm(resid) / math.sqrt(1 + coef @ coef))
                rec[f"{kind}_2m_gain_bare"] = float(np.linalg.norm(b))
                rec[f"{kind}_2m_correction_norm"] = float(math.sqrt(coef @ coef))
            out.append(rec)
            print(json.dumps(rec), flush=True)
    return out


def run_symbol(ex, kset, project_PE=False):
    """Second-order effective readings of even Q modes after the first-order odd-mode corrections; band entries of
    B = L2* L2 and A = L1* L1, and T(th)^2 = sum_n B_{k+n,k} e^{i n th} at th = pi/2 (complex Fourier basis)."""
    K, M = ex.K, ex.M
    R0, R1, R2 = ex.R
    nm = 2 * M + 1
    colQ = lambda k: (2 * K + 1) + k + K
    colP = lambda k: k + K
    n0 = np.einsum("ij,ij->j", R0.conj(), R0).real
    def L12(k):
        c = colQ(k)
        r1 = R1[:, c]
        v = np.zeros(R0.shape[1], dtype=complex)
        for mm in (k - 1, k + 1):
            if abs(mm) > K:
                continue
            for cc in (colP(mm), colQ(mm)):
                v[cc] = -np.vdot(R0[:, cc], r1) / n0[cc]
        L1 = r1 + R0 @ v
        L2 = R2[:, c] + R1 @ v
        proj = [colP(0), colQ(0)]
        if project_PE:
            proj += [colP(mm) for mm in (k - 2, k, k + 2) if abs(mm) <= K]
        for cc in proj:
            L2 = L2 - np.vdot(R0[:, cc], L2) / n0[cc] * R0[:, cc]
        return L1, L2, v
    out = []
    for k in kset:
        if k + 4 > K - 1:
            continue
        L = {kk: L12(kk) for kk in (k, k + 2, k + 4)}
        b = [np.vdot(L[k + n][1], L[k][1]) for n in (0, 2, 4)]
        a = [np.vdot(L[k + n][0], L[k][0]) for n in (0, 2, 4)]
        T2 = b[0].real - 2 * b[1].real + 2 * b[2].real
        T2_gen = lambda th: float(b[0].real + 2 * (b[1] * np.exp(2j * th)).real + 2 * (b[2] * np.exp(4j * th)).real)
        A2 = a[0].real - 2 * a[1].real + 2 * a[2].real
        Ra = slice(3 * nm + 1, 4 * nm + 1)
        L1k = L[k][0]
        ra_frac = float(np.linalg.norm(L1k[Ra]) / np.linalg.norm(L1k))
        rec = {"k": k, "B_kk": b[0].real, "B_k+2,k": [b[1].real, b[1].imag], "B_k+4,k": [b[2].real, b[2].imag],
               "T2_pi2": T2, "T_pi2": math.sqrt(max(T2, 0)), "T2_theta": {f"{t:.4f}": T2_gen(t) for t in
                                                                           np.linspace(0, math.pi / 2, 7)},
               "A_kk": a[0].real, "A_k+2,k": [a[1].real, a[1].imag], "A_k+4,k": [a[2].real, a[2].imag],
               "A_symbol_pi2": A2, "L1_Ra_fraction": ra_frac, "first_order_corr_norm": float(np.linalg.norm(L[k][2]))}
        out.append(rec)
        print(json.dumps({x: rec[x] for x in ("k", "B_kk", "B_k+2,k", "B_k+4,k", "T_pi2", "A_kk", "A_symbol_pi2",
                                              "L1_Ra_fraction")}), flush=True)
    return out


def main():
    path, prefix = sys.argv[1], sys.argv[2]
    modes = sys.argv[3:] or ["gains"]
    ex = Expanded(path)
    if os.environ.get("R6B_ZERO_KERNEL") == "1":         # even-Q columns of R0 are exactly zero at d = pi/2
        for j, (sec, ch, kind, k) in enumerate(ex.lin):
            if ch == "Q" and k % 2 == 0 and k != 0:
                ex.Rr[0][:, j] = 0.0
        prefix = prefix + "_zeroker"
    res = {"input": path, "K": ex.K, "d": ex.d, "imag_after_real_basis": ex.imag, "t_real": ex.t_real}
    print(json.dumps(res), flush=True)
    if "gains" in modes:
        res["gains"] = run_gains(ex, prefix, [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
                                 [8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024])
    if "gainsfast" in modes:
        res["gains"] = run_gains(ex, prefix, [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [32, 64, 128, 192, 256])
    if "p1fix" in modes:
        res["p1"] = run_p1(ex, [8, 16, 32, 64, 128, 256, 512, 1024], eps=1e-6)
    if "p1" in modes:
        res["p1"] = run_p1(ex, [8, 16, 32, 64, 128, 256, 512, 1024])
    if "directions" in modes:
        res["directions"] = run_directions(ex, [(3e-4, K) for K in (128, 256, 512, 1024)] +
                                           [(1e-4, K) for K in (128, 256, 512, 1024)] +
                                           [(1e-3, 512), (3e-3, 512), (1e-2, 512)])
    if "dirs1024" in modes:
        res["directions"] = run_directions(ex, [(3e-4, 1024), (1e-4, 1024), (3e-3, 1024)])
    if "gainsbig" in modes:
        res["gains"] = run_gains(ex, prefix, [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], [512, 640, 768, 896, 1024])
    if "symbolhi" in modes:
        res["symbol"] = run_symbol(ex, [500, 760, 1000])
    if "singlemode" in modes:
        res["singlemode"] = run_singlemode(ex, [3e-4, 1e-4], [1, 2, 4, 8, 16, 32, 64, 128, 250])
    if "symbol" in modes:
        res["symbol"] = run_symbol(ex, [16, 32, 64, 96, 128, 192, 256, 320, 384, 448, 500, 760, 1000])
        res["symbol_PEproj"] = run_symbol(ex, [64, 256, 500, 1000], project_PE=True)
    json.dump(res, open(prefix + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
