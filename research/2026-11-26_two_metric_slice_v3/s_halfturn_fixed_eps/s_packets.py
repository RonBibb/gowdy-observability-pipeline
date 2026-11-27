"""Route S, S-b discriminating test: the full positive-amplitude target map F_eps on selected inputs at d = pi/2.

Three modes:
  build EPS OUT.npz            sector-E expansion (6B's R0 + eps R1 + eps^2 R2, assembled by T1's t1_big_speed.assemble,
                               imported read-only) at K = 2048; saves the order-zero weakest packet (lowest eigenvector of
                               the order-zero Gram, unit L2) and the maximizer of T1's surrogate speed ratio
                               ||F_0 u||_{H^2} / ||A_3 u|| (order-three readings), both in unit-L2 real coordinates.
  apply IN.npz WHICH OUT.json  integrates one saved vector (WHICH = packet or maximizer) through the full linearization
                               (T1's t1_maps.T1System, imported read-only; no expansion), readings backward to
                               t = 2 + pi/2 and targets forward to tau = 40, and reports on that same input:
                                 ratio_v      = ||F_eps u||_{H^2} / ||O_eps u||_3
                                 ratio_v_F0   = ||F_0 u||_{H^2} / ||O_eps u||_3
                                 defect_F     = ||(F_eps - F_0) u||_{H^2} / ||O_eps u||_3
                                 defect_O     = ||G_0 Pi_P (O_eps - O_0) u||_{H^2} / ||O_eps u||_3
                                 defect_D     = ||D_eps u||_{H^2} / ||O_eps u||_3,  D_eps = (F_eps - F_0) - G_0 Pi_P (O_eps - O_0)
                               with G_0 = F_0 (O_0|_P)^+ the exact eps = 0 readings-to-speed map (per-mode least squares on
                               the P-channel rows OP, Rc, Lc), and the order-zero gain as a reproduction control.
  apply6b DIRS.json CASE SECTOR OUT.json   the same for one of 6B's saved directions (weakest_directions.json).
Norms: T1's order three (OP, OQ in H^4; Rc, Ra in H^3; Lc scalar), speed in H^2; order-zero gain in wave-4 norms.
"""
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, y0

V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets")
import t1_maps as M  # noqa: E402

D = math.pi / 2
C = 2.0 + D
E15 = math.exp(0.2)
R2 = math.sqrt(2.0)


def hs(coef, s):
    """H^s norm (dth/2pi) of a real function from its rfft/n coefficients, Nyquist dropped."""
    L = len(coef)
    k = np.arange(L - 1).astype(float)
    w = (1 + k * k) ** (s / 2)
    c = coef[:L - 1]
    return float(math.sqrt(abs(c[0]) ** 2 * w[0] ** 2 + 2 * np.sum((np.abs(c[1:]) * w[1:]) ** 2)))


def build(eps, out, K=2048):
    import scipy.linalg as sl
    import scipy.sparse.linalg as spl
    import scipy.sparse as sp
    import t1_big_speed as B
    t0 = time.time()
    A0, colk, colc, rowm, rowLc = B.assemble(K, eps)
    w3row = np.where(rowLc, 1.0, (1 + rowm ** 2) ** 1.5)
    A3 = sp.diags(w3row) @ A0
    win = (1 + colk.astype(float) ** 2) ** 1.5
    A3n = (A3 @ sp.diags(1 / win)).tocsc()
    A0n = A0.tocsc()
    G0 = (A0n.T @ A0n).toarray()
    lam, vec = sl.eigh(G0, subset_by_index=[0, 1])
    y_packet = vec[:, 0]
    G3 = (A3n.T @ A3n).toarray()
    L3 = sl.cholesky(G3, lower=True)
    Dv = B.f0_diag(colk, colc)["v"] / win
    n = len(colk)
    op = spl.LinearOperator((n, n), matvec=lambda x: Dv * sl.solve_triangular(L3, np.ravel(x), lower=True, trans="T"),
                            rmatvec=lambda y: sl.solve_triangular(L3, Dv * np.ravel(y), lower=True), dtype=float)
    sv = spl.svds(op, k=1, which="LM", return_singular_vectors=True, tol=1e-10, maxiter=4000)
    yv = sl.solve_triangular(L3, sv[2][0], lower=True, trans="T")     # H^3-normalized column coordinates
    y_max = yv / win                                                   # unit-L2 column coordinates
    y_max /= np.linalg.norm(y_max)
    rec = {"eps": eps, "K": K, "lam0": float(lam[0]), "gain0_packet": float(math.sqrt(lam[0])),
           "lam1": float(lam[1]), "C_v_surrogate": float(sv[1][0]),
           "packet_P_fraction": float(np.sum(y_packet[colc == "P"] ** 2)),
           "packet_k_centroid": float(np.sum(y_packet ** 2 * colk)),
           "max_P_fraction": float(np.sum(y_max[colc == "P"] ** 2)), "max_k_centroid": float(np.sum(y_max ** 2 * colk)),
           "expansion_readings_s3_packet": float(np.linalg.norm(A3 @ y_packet)),
           "expansion_readings_s3_max": float(np.linalg.norm(A3 @ y_max)),
           "wall_s": time.time() - t0}
    np.savez(out, colk=colk, colc=colc, y_packet=y_packet, y_max=y_max, meta=json.dumps(rec))
    print(json.dumps(rec), flush=True)


def grids(colk, colc, y, n):
    th = 2 * math.pi * np.arange(n) / n
    fP = np.zeros(n)
    fQ = np.zeros(n)
    for k, c, v in zip(colk, colc, y):
        if v == 0:
            continue
        if c == "P":
            fP += v * (1.0 if k == 0 else R2 * np.cos(k * th))
        else:
            fQ += v * R2 * np.sin(k * th)
    return fP, fQ


def u_c(k):
    k = np.asarray(k, dtype=float)
    kk = np.where(k == 0, 1.0, k)
    u = math.pi * (j0(2 * kk) * y0(kk * C) - y0(2 * kk) * j0(kk * C))
    return np.where(k == 0, 2 * math.log(C / 2), u)


def analyze(fP, fQ, eps, label, extra=None):
    t0 = time.time()
    n = len(fP)
    sysm = M.T1System(eps, 0, n, "E", custom=(fP[None, :], fQ[None, :], [("custom", label, 0)]))
    tau_c = -math.log(M.A0 + D)
    sol = solve_ivp(sysm.rhs, (M.TAU0, tau_c), sysm.y0.copy(), method="DOP853", rtol=1e-12, atol=1e-14, t_eval=[tau_c])
    assert sol.success
    R = sysm.readings(tau_c, sol.y[:, -1])
    t_r = time.time() - t0
    sol = solve_ivp(sysm.rhs, (M.TAU0, 40.0), sysm.y0.copy(), method="DOP853", rtol=1e-11, atol=1e-13, t_eval=[40.0])
    assert sol.success
    F = sysm.fields(40.0, sol.y[:, -1])
    t_f = time.time() - t0 - t_r
    co = lambda x: np.fft.rfft(x) / n
    FP, FQ = co(fP), co(fQ)
    L = len(FP)
    k = np.arange(L).astype(float)
    vel = {f"H{s}": math.sqrt(hs(FP, s) ** 2 + hs(FQ, s) ** 2) for s in (0, 3)}
    parts3 = {"OP": hs(R["OP"][0], 4), "OQ": hs(R["OQ"][0], 4), "Rc": hs(R["Rc"][0], 3), "Ra": hs(R["Ra"][0], 3),
              "Lc": float(abs(R["Lc"][0]))}
    parts0 = {"OP": hs(R["OP"][0], 1), "OQ": hs(R["OQ"][0], 1), "Rc": hs(R["Rc"][0], 0), "Ra": hs(R["Ra"][0], 0),
              "Lc": float(abs(R["Lc"][0]))}
    rd3 = math.sqrt(sum(v * v for v in parts3.values()))
    rd0 = math.sqrt(sum(v * v for v in parts0.values()))
    # exact eps = 0 maps on the same input
    dv0 = np.where(k == 0, -2.0, -2 * j0(2 * k)) * FP
    uc = u_c(k)
    OP0 = uc * FP
    Rc0 = 1j * k * uc * FP
    Lc0 = float(uc[0] * FP[0].real)
    dv = F["v"][0]
    # G_0 Pi_P (O_eps - O_0): per-mode least squares on the P-channel rows, order-three weights
    dOP = R["OP"][0] - OP0
    dRc = R["Rc"][0] - Rc0
    dLc = float(R["Lc"][0]) - Lc0
    w4 = (1 + k * k) ** 2
    w3 = (1 + k * k) ** 1.5
    o1 = w4 * uc
    o2 = 1j * k * w3 * uc
    num = np.conj(o1) * (w4 * dOP) + np.conj(o2) * (w3 * dRc)
    den = np.abs(o1) ** 2 + np.abs(o2) ** 2
    fhat = num / den
    # k = 0: rows OP_0 (weight 1) and Lc, direction (u0, u0)
    fhat[0] = (uc[0] * (dOP[0].real + dLc)) / (2 * uc[0] ** 2)
    gdv = np.where(k == 0, -2.0, -2 * j0(2 * k)) * fhat
    s2 = lambda x: hs(x, 2)
    rec = {"label": label, "eps": eps, "n": n, "velocity_norms": vel, "readings_s3": rd3, "readings_s3_channels": parts3,
           "readings_s0": rd0, "gain_s0_D": rd0 / vel["H0"], "gain_s3_per_H3": rd3 / vel["H3"],
           "dv_H2_full": s2(dv), "dv_H2_F0": s2(dv0), "ratio_v": s2(dv) / rd3, "ratio_v_F0": s2(dv0) / rd3,
           "defect_F": s2(dv - dv0) / rd3, "defect_O": s2(gdv) / rd3, "defect_D": s2(dv - dv0 - gdv) / rd3,
           "F_eps_minus_F0_per_unit_H3": s2(dv - dv0) / vel["H3"],
           "constraint_defect": float(sysm.defect[0]), "wall_readings_s": t_r, "wall_fields_s": t_f}
    if extra:
        rec.update(extra)
    return rec


def apply_saved(path, which, out):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    colk, colc = z["colk"], z["colc"]
    y = z[f"y_{which}"]
    kmax = int(colk[np.nonzero(np.abs(y) > 0)[0]].max())
    n = 2 * kmax + 96
    n += n % 2
    fP, fQ = grids(colk, colc, y, n)
    rec = analyze(fP, fQ, meta["eps"], f"{which}_K{meta['K']}_e{meta['eps']}", {"build_meta": meta, "source": path})
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("build_meta",)}), flush=True)


def apply_6b(path, case, sector, out):
    Dd = json.load(open(path))
    e = Dd["cases"][case]
    rec6 = e["sectors"][sector]
    kP = rec6["fP_fourier"]["k"]
    cP = np.array(rec6["fP_fourier"]["re"]) + 1j * np.array(rec6["fP_fourier"]["im"])
    cQ = np.array(rec6["fQ_fourier"]["re"]) + 1j * np.array(rec6["fQ_fourier"]["im"])
    kmax = int(max(abs(kk) for kk, a1, a2 in zip(kP, cP, cQ) if abs(a1) + abs(a2) > 0))
    n = 2 * kmax + 96
    n += n % 2
    th = 2 * math.pi * np.arange(n) / n
    fP = np.zeros(n, dtype=complex)
    fQ = np.zeros(n, dtype=complex)
    for kk, a1, a2 in zip(kP, cP, cQ):
        if a1 != 0:
            fP += a1 * np.exp(1j * kk * th)
        if a2 != 0:
            fQ += a2 * np.exp(1j * kk * th)
    imag_rel = float(max(np.abs(fP.imag).max(), np.abs(fQ.imag).max()) / max(np.abs(fP.real).max(), np.abs(fQ.real).max()))
    rec = analyze(fP.real.copy(), fQ.real.copy(), float(e["eps"]), f"6B_case{case}_{sector}_K{e['K']}",
                  {"gain_6B_saved": rec6.get("gain"), "imag_part_rel": imag_rel, "source": path})
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "build":
        build(float(a[2]), a[3])
    elif a[1] == "apply":
        apply_saved(a[2], a[3], a[4])
    elif a[1] == "apply6b":
        apply_6b(a[2], int(a[3]), a[4], a[5])


def integrate_raw(fP, fQ, eps):
    n = len(fP)
    sysm = M.T1System(eps, 0, n, "E", custom=(fP[None, :], fQ[None, :], [("custom", "raw", 0)]))
    tau_c = -math.log(M.A0 + D)
    sol = solve_ivp(sysm.rhs, (M.TAU0, tau_c), sysm.y0.copy(), method="DOP853", rtol=1e-12, atol=1e-14, t_eval=[tau_c])
    assert sol.success
    R = sysm.readings(tau_c, sol.y[:, -1])
    sol = solve_ivp(sysm.rhs, (M.TAU0, 40.0), sysm.y0.copy(), method="DOP853", rtol=1e-11, atol=1e-13, t_eval=[40.0])
    assert sol.success
    F = sysm.fields(40.0, sol.y[:, -1])
    out = {ch: np.asarray(R[ch][0]) for ch in ("OP", "OQ", "Rc", "Ra")}
    out["Lc"] = float(R["Lc"][0])
    out["v"] = np.asarray(F["v"][0])
    return out


SCALE = float(__import__("os").environ.get("S_SPLIT_SCALE", "1"))


def apply_split(path, which, out, Ksplit=64):
    """Linearity: integrate the |k| <= Ksplit part on a small grid and the rest, normalized to unit L2, on the full grid,
    then combine. Keeps the absolute integration floor of the large grid from entering the order-three (H^4) norms of a
    low-frequency input."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    colk, colc = z["colk"], z["colc"]
    y = z[f"y_{which}"]
    lo = colk <= Ksplit
    ylo, yhi = np.where(lo, y, 0.0), np.where(lo, 0.0, y)
    nhi = float(np.linalg.norm(yhi))
    kmax = int(colk[np.nonzero(np.abs(y) > 0)[0]].max())
    n_big = 2 * kmax + 96
    n_big += n_big % 2
    n_small = 4 * Ksplit + 64
    t0 = time.time()
    parts = []
    for yy, n, scale in ((ylo, n_small, 1.0), (yhi / nhi if nhi > 0 else yhi, n_big, nhi)):
        fP, fQ = grids(colk, colc, yy, n)
        # linearity: integrate SCALE * input so that the absolute tolerance is negligible next to every excited mode
        r = integrate_raw(SCALE * fP, SCALE * fQ, meta["eps"])
        parts.append((r, scale / SCALE, n))
    L = n_big // 2 + 1
    pad = lambda a: np.concatenate([a, np.zeros(L - len(a), dtype=a.dtype)]) if len(a) < L else a[:L]
    # spectral cutoff of the low part: its physical output lives on m <= Ksplit + MARGIN (the cascade adds one mode per
    # order of eps); beyond that the small grid holds only the integrator floor, which the H^4 weight would amplify
    MARGIN = int(__import__("os").environ.get("S_CUT_MARGIN", "-1"))
    omitted = {}
    if MARGIN >= 0:
        mcut = Ksplit + MARGIN
        r0 = parts[0][0]
        for ch, sw in (("OP", 4), ("OQ", 4), ("Rc", 3), ("Ra", 3)):
            c = np.asarray(r0[ch]).copy()
            mm = np.arange(len(c)).astype(float)
            tail = np.where(mm > mcut, c, 0)
            omitted[ch] = hs(tail, sw) * parts[0][1]
            c[mm > mcut] = 0
            r0[ch] = c
        omitted["mcut"] = mcut
    R = {ch: sum(pad(p[ch]) * s for p, s, _ in parts) for ch in ("OP", "OQ", "Rc", "Ra", "v")}
    R["Lc"] = sum(p["Lc"] * s for p, s, _ in parts)
    fP, fQ = grids(colk, colc, y, n_big)
    co = lambda x: np.fft.rfft(x) / n_big
    FP, FQ = co(fP), co(fQ)
    k = np.arange(L).astype(float)
    vel = {f"H{s}": math.sqrt(hs(FP, s) ** 2 + hs(FQ, s) ** 2) for s in (0, 3)}
    parts3 = {"OP": hs(R["OP"], 4), "OQ": hs(R["OQ"], 4), "Rc": hs(R["Rc"], 3), "Ra": hs(R["Ra"], 3), "Lc": abs(R["Lc"])}
    rd3 = math.sqrt(sum(v * v for v in parts3.values()))
    dv0 = np.where(k == 0, -2.0, -2 * j0(2 * k)) * FP
    uc = u_c(k)
    dOP, dRc, dLc = R["OP"] - uc * FP, R["Rc"] - 1j * k * uc * FP, R["Lc"] - float(uc[0] * FP[0].real)
    w4, w3 = (1 + k * k) ** 2, (1 + k * k) ** 1.5
    o1, o2 = w4 * uc, 1j * k * w3 * uc
    fhat = (np.conj(o1) * (w4 * dOP) + np.conj(o2) * (w3 * dRc)) / (np.abs(o1) ** 2 + np.abs(o2) ** 2)
    fhat[0] = (uc[0] * (dOP[0].real + dLc)) / (2 * uc[0] ** 2)
    gdv = np.where(k == 0, -2.0, -2 * j0(2 * k)) * fhat
    dv = R["v"]
    s2 = lambda x: hs(x, 2)
    raw_out = __import__("os").environ.get("S_SPLIT_RAW")
    if raw_out:
        np.savez(raw_out, **{ch: R[ch] for ch in ("OP", "OQ", "Rc", "Ra", "v")}, Lc=R["Lc"], FP=FP, FQ=FQ)
    rec = {"label": f"{which}_K{meta['K']}_e{meta['eps']}_split{Ksplit}_scale{SCALE:g}", "eps": meta["eps"],
           "Ksplit": Ksplit, "input_scale": SCALE, "low_part_cutoff_omitted_s3": omitted, "n_small": n_small,
           "n_big": n_big, "high_part_L2": nhi, "velocity_norms": vel, "readings_s3": rd3, "readings_s3_channels": parts3,
           "gain_s3_per_H3": rd3 / vel["H3"], "dv_H2_full": s2(dv), "dv_H2_F0": s2(dv0), "ratio_v": s2(dv) / rd3,
           "ratio_v_F0": s2(dv0) / rd3, "defect_F": s2(dv - dv0) / rd3, "defect_O": s2(gdv) / rd3,
           "defect_D": s2(dv - dv0 - gdv) / rd3, "build_meta": meta, "wall_s": time.time() - t0}
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps({k_: v for k_, v in rec.items() if k_ != "build_meta"}), flush=True)


if __name__ == "__main__" and sys.argv[1] == "apply_split":
    apply_split(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 64)
