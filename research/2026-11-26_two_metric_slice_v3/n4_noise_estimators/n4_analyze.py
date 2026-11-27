#!/usr/bin/env python3
"""Route N4: estimators of the speed change dv (H^2) from two-metric readings (T1 order-3 norms), with noise.

E1  v = G0 y, G0 = F0 (O0|P)^+ from the eps = 0 map at the estimator delay (no inversion of the eps-map).
E2  Tikhonov over admissible |k| <= K: argmin ||O_eps f - y||^2 + alpha^2 ||f||_{H^3}^2, then v = F_eps f;
    alpha by Morozov's discrepancy principle (tau = 1.1, noise norm known); E2_0 is alpha = 0 (pseudo-inverse).
Configurations D (both full metrics) and A (terminal metric only); same truths and the same noise draws throughout.
Everything is linear at the background and on the finite band of the maps.

usage:
  python -B n4_analyze.py truths K OUT_TRUTHS.npz        write the truth velocities (for the independent integration)
  python -B n4_analyze.py study K OUT_PREFIX [TRUTH_MAPS.npz]
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

T1_DIR = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/t1_asymptotic_targets"
sys.path.insert(0, T1_DIR)
import t1_analyze as TA  # noqa: E402  (wvec, reading_matrix, null_basis, parse: T1's norms, unchanged)

SCR = "/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/n4"
EPS = 1e-4
ETA2 = 3e-6
LEVELS = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
NDRAW = 32
TAU = 1.1
KB = 8
SEED = 20261126
TARGET = 1e-3
KR_MARGIN = 4
RCOND_G0 = 1e-6
NOISE_TYPES = {"W": 1, "BL": 2}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class Maps:
    """Both parity classes side by side: columns = basis velocities (E then O), rows = T1's weighted coefficients."""

    def __init__(self, path):
        self.path = path
        z = np.load(path, allow_pickle=False)
        self.z = z
        self.meta = json.loads(str(z["meta"]))
        self.K, self.n = self.meta["K"], self.meta["n"]
        labs = []
        for cls in ("E", "O"):
            for lab in z[f"{cls}_labels"]:
                comp, trig, k = TA.parse(str(lab))
                labs.append((cls, comp, trig, k))
        self.labels = labs
        self.k = np.array([lab[3] for lab in labs])
        self.comp = np.array([lab[1] for lab in labs])
        self.wts = np.where(self.k == 0, 1.0, (1 + self.k.astype(float) ** 2) ** 1.5 / math.sqrt(2))
        nE = len(z["E_labels"])
        NE, NO = TA.null_basis(z["E_defect"]), TA.null_basis(z["O_defect"])
        N = np.zeros((len(labs), NE.shape[1] + NO.shape[1]))
        N[:nE, :NE.shape[1]] = NE
        N[nE:, NE.shape[1]:] = NO
        self.N = N
        dfc = np.zeros(len(labs))
        if np.linalg.norm(z["O_defect"]) >= 1e-9:
            dfc[nE:] = z["O_defect"]
        self.defect = dfc
        self.M = np.concatenate([TA.wvec(z["E_end_v"], 2).T, TA.wvec(z["O_end_v"], 2).T], axis=1)
        self.L = self.n // 2 + 1
        self.KR = self.K + KR_MARGIN
        self._A = {}

    def mask(self, cfg):
        """Reading rows kept: frequency <= K + 4 (inputs |k| <= K reach k + j only at order eps^j; the rows above carry
        H^4-weighted roundoff of about 5e-9 per unit H^3, B6's floor)."""
        return row_freq(self.L, cfg) <= self.KR

    def freq(self, cfg):
        return row_freq(self.L, cfg)[self.mask(cfg)]

    def A(self, d, cfg):
        key = (d, cfg)
        if key not in self._A:
            full = np.concatenate([TA.reading_matrix(self.z, "E", d, cfg, 3),
                                   TA.reading_matrix(self.z, "O", d, cfg, 3)], axis=1)
            self._A[key] = full[self.mask(cfg)]
        return self._A[key]

    def index(self, cls, comp, trig, k):
        return self.labels.index((cls, comp, trig, k))


def row_freq(L, cfg):
    blk = np.concatenate([[0], np.arange(1, L - 1), np.arange(1, L - 1)])
    parts = [blk] * (3 if cfg == "A" else 4)
    if cfg == "D":
        parts.append(np.array([0]))
    return np.concatenate(parts)


class E1:
    """G0 = F0 (O0 restricted to longitudinal inputs)^+, in H^3-normalized input coordinates."""

    def __init__(self, maps0, d, cfg, rcond=RCOND_G0):
        A0, M0 = maps0.A(d, cfg), maps0.M
        P = maps0.comp == "P"
        Aw = A0[:, P] / maps0.wts[P]
        Mw = M0[:, P] / maps0.wts[P]
        sv = np.linalg.svd(Aw, compute_uv=False)
        self.G = Mw @ np.linalg.pinv(Aw, rcond=rcond)
        self.info = {"delay": d, "cfg": cfg, "n_long_inputs": int(P.sum()),
                     "n_dropped_rcond": int((sv < rcond * sv[0]).sum()),
                     "sv_min_kept_H3": float(sv[sv >= rcond * sv[0]][-1]),
                     "max_transverse_speed_eps0": float(np.max(np.abs(M0[:, ~P]))),
                     "max_speed_any_eps0": float(np.max(np.abs(M0)))}
        # exact-kernel control: G0 O0 = F0 on longitudinal inputs, G0 O0 ~ 0 on transverse ones
        R = self.G @ A0 - M0
        nrm = np.linalg.norm(M0, axis=0)
        self.info["ctl_longitudinal_rel_max"] = float(np.max(np.linalg.norm(R[:, P], axis=0)
                                                             / np.maximum(nrm[P], 1e-300)))
        self.info["ctl_transverse_abs_max_perH3"] = float(np.max(np.linalg.norm(R[:, ~P], axis=0) / maps0.wts[~P]))

    def __call__(self, Y):
        return self.G @ Y


class E2:
    """Tikhonov in H^3-whitened admissible coordinates z (x = T z, ||x||_{H^3} = ||z||)."""

    def __init__(self, maps, d, cfg):
        A = maps.A(d, cfg)
        Qw, Rw = np.linalg.qr(maps.wts[:, None] * maps.N)
        T = maps.N @ np.linalg.inv(Rw)
        U, s, Vt = np.linalg.svd(A @ T, full_matrices=False)
        self.U, self.s = U, s
        self.X = T @ Vt.T
        self.B = maps.M @ self.X
        k2w = np.where(maps.k == 0, 1.0, (1 + maps.k.astype(float) ** 2) / math.sqrt(2))
        self.wH2 = k2w
        self.wts = maps.wts
        self.info = {"delay": d, "cfg": cfg, "rank": int(len(s)), "s_max": float(s[0]), "s_min": float(s[-1]),
                     "C_vel_H3": float(1 / s[-1]),
                     "C_vel_H2": float(np.linalg.svd((k2w[:, None] * self.X) / s, compute_uv=False)[0]),
                     "C_v": float(np.linalg.svd(self.B / s, compute_uv=False)[0])}

    def filt(self, alpha):
        a2 = np.asarray(alpha, dtype=float) ** 2
        s = self.s[:, None]
        return np.where(a2[None, :] == 0, 1 / s, s / (s * s + a2[None, :]))

    def solve(self, Y, alpha):
        beta = self.U.T @ Y
        F = self.filt(alpha) * beta
        return self.B @ F, self.X @ F

    def dpr_alpha(self, Y, target_in):
        """Post hoc: in-range discrepancy, ||U^T (A x_alpha - y)|| = target_in (tau times the expected in-range noise)."""
        beta = self.U.T @ Y
        nd = Y.shape[1]
        s2 = (self.s ** 2)[:, None]
        b2 = beta ** 2
        t2 = np.asarray(target_in) ** 2
        lo = np.full(nd, math.log(self.s[-1]) - 30.0)
        hi = np.full(nd, math.log(self.s[0]) + 30.0)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            a2 = np.exp(2 * mid)[None, :]
            r2 = np.sum((a2 / (s2 + a2)) ** 2 * b2, axis=0)
            big = r2 > t2
            hi = np.where(big, mid, hi)
            lo = np.where(big, lo, mid)
        return np.exp(0.5 * (lo + hi))

    def dp_alpha(self, Y, noise_norm):
        """Morozov: ||A x_alpha - y|| = tau ||eta||; returns alpha, infeasible flag, out-of-range residual norm."""
        beta = self.U.T @ Y
        rperp2 = np.sum((Y - self.U @ beta) ** 2, axis=0)
        target2 = (TAU * noise_norm) ** 2
        nd = Y.shape[1]
        alpha = np.zeros(nd)
        infeasible = rperp2 >= target2
        s2 = (self.s ** 2)[:, None]
        b2 = beta ** 2
        lo = np.full(nd, math.log(self.s[-1]) - 30.0)
        hi = np.full(nd, math.log(self.s[0]) + 30.0)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            a2 = np.exp(2 * mid)[None, :]
            r2 = np.sum((a2 / (s2 + a2)) ** 2 * b2, axis=0) + rperp2
            big = r2 > target2
            hi = np.where(big, mid, hi)
            lo = np.where(big, lo, mid)
        alpha = np.where(infeasible, 0.0, np.exp(0.5 * (lo + hi)))
        return alpha, infeasible, np.sqrt(rperp2)


def unit_noise(m, rows, type_id, level_id, j):
    rng = np.random.default_rng([SEED, type_id, level_id, j])
    xi = np.zeros(m)
    xi[rows] = rng.standard_normal(len(rows))
    return xi / np.linalg.norm(xi)


def make_truths(me, tikD):
    n = len(me.labels)
    out = {}
    x = np.zeros(n)
    i2 = me.index("E", "P", "cos", 2)
    x[i2] = 1 / me.wts[i2]
    out["T_L2"] = x
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal(n) * (1 + me.k.astype(float) ** 2) ** -2.5
    d = me.defect
    if np.linalg.norm(d) > 0:
        x = x - (d @ x) / (d @ d) * d
    x = x / np.linalg.norm(me.wts * x)
    out["T_sm"] = x
    w = tikD.X[:, -1]
    w = w / np.linalg.norm(me.wts * w)
    out["T_mix"] = out["T_sm"] + 10 * w
    out["_weak_D"] = w
    return out


def adversarial(G0, tik):
    """sup over admissible x of ||(G0 A - M) x|| / ||A x||; returns (ratio, x with unit H^3 norm)."""
    Mop = G0.G @ tik.U - tik.B / tik.s
    u, c, vt = np.linalg.svd(Mop, full_matrices=False)
    x = tik.X @ (vt[0] / tik.s)
    x = x / np.linalg.norm(tik.wts * x)
    return float(c[0]), x


DSTAR_DIST = {2: math.pi / 2 - 1.5642893681409829, 4: math.pi / 2 - 1.5691038456212136,
              6: math.pi / 2 - 1.5700378661381179, 8: math.pi / 2 - 1.570368416377969,
              10: math.pi / 2 - 1.5705220803636173}


def dist_formula_bias(m0, x, d_data, d_est):
    """Even longitudinal modes: reading ~ sin(k (d - d*_k)), d*_k the nearest kernel below pi/2 (B6 values for k <= 6,
    pi/2 - (1/2 - 1/c)/(8 k^2) above); the estimator built at d_est rescales mode k by the ratio of the two sines."""
    c = 2 + math.pi / 2
    v = np.zeros(m0.M.shape[0])
    for j, (cls, comp, trig, k) in enumerate(m0.labels):
        if comp != "P" or k == 0 or k % 2:
            continue
        dist = DSTAR_DIST.get(k, (0.5 - 1 / c) / (8 * k * k))
        ds = math.pi / 2 - dist
        ratio = math.sin(k * (d_data - ds)) / math.sin(k * (d_est - ds))
        v += (ratio - 1) * m0.M[:, j] * x[j]
    return v


def coeff_to_hat(me, x, Kt):
    cP = np.zeros(Kt + 1, complex)
    cQ = np.zeros(Kt + 1, complex)
    for xi, (cls, comp, trig, k) in zip(x, me.labels):
        c = xi if trig == "cos" else -1j * xi
        (cP if comp == "P" else cQ)[k] += c
    return cP, cQ


def wvec_trunc(coef, sigma, L):
    return TA.wvec(coef[:, :L], sigma)


def summarize(e, nrm, vnorm):
    """RMS of e with delta-method standard error, relative to vnorm; amplification e/nrm."""
    e = np.asarray(e)
    ms = np.mean(e ** 2)
    rms = math.sqrt(ms)
    se = float(np.std(e ** 2, ddof=1) / (2 * rms * math.sqrt(len(e)))) if rms > 0 and len(e) > 1 else 0.0
    amp = e / nrm
    return {"rms_rel": rms / vnorm, "se_rms_rel": se / vnorm, "rms_abs": rms, "amp_rms": float(np.sqrt(np.mean(amp ** 2))),
            "amp_max": float(np.max(amp)), "amp_min": float(np.min(amp))}


def sigma_star(levels, rms_rel, bias_rel):
    if bias_rel > TARGET:
        return None
    ok = [(s, r) for s, r in zip(levels, rms_rel) if s > 0]
    prev = None
    for s, r in ok:
        if r > TARGET:
            if prev is None:
                return {"below_grid": True, "value": None}
            s0, r0 = prev
            t = (math.log(TARGET) - math.log(r0)) / (math.log(r) - math.log(r0))
            return {"value": float(math.exp(math.log(s0) + t * (math.log(s) - math.log(s0)))), "bracket": [s0, s]}
        prev = (s, r)
    return {"value": None, "above_grid": True, "note": "target met at every scanned level (sigma* > 1e-3)"}


def project_admissible(maps, x):
    d = maps.defect
    if np.linalg.norm(d) == 0:
        return x
    return x - (d @ x) / (d @ d) * d


def study(K, prefix, truth_maps=None, mode="first"):
    t0 = time.time()
    stem = "maps" if mode == "first" else "mapsR"
    p0 = f"{SCR}/{stem}_e0_eta0_K{K}.npz"
    pe = f"{SCR}/{stem}_e1e-4_eta0_K{K}.npz"
    p2 = f"{SCR}/{stem}_e1e-4_eta3e-6_K{K}.npz"
    m0, me = Maps(p0), Maps(pe)
    m2 = Maps(p2) if os.path.exists(p2) else None
    L = me.L
    fD = me.freq("D")
    mD = len(fD)
    nA = len(me.freq("A"))
    rowsA = np.arange(nA)
    assert np.array_equal(fD[:nA], me.freq("A"))
    supp = {"W": np.nonzero(fD <= K)[0], "BL": np.nonzero(fD <= KB)[0]}
    inputs = {"maps": {p: sha(p) for p in [p0, pe] + ([p2] if m2 else [])}}
    rec = {"K": K, "n": me.n, "eps": EPS, "eta2": ETA2, "levels": LEVELS, "ndraw": NDRAW, "tau": TAU, "KB": KB,
           "reading_rows_kept_up_to_frequency": me.KR, "rcond_G0": RCOND_G0, "inputs": inputs,
           "dims": {"m_D": mD, "m_A": nA, "n_inputs": len(me.labels), "n_admissible": me.N.shape[1],
                    "dim_W": int(len(supp["W"])), "dim_BL": int(len(supp["BL"]))}}
    nE = len(me.z["E_labels"])
    AD = me.A("pi2", "D")
    sE = np.max(np.abs(AD[:, :nE]), axis=1) > 1e-13 * np.max(np.abs(AD))
    sO = np.max(np.abs(AD[:, nE:]), axis=1) > 1e-13 * np.max(np.abs(AD))
    rec["dims"]["reading_rows_both_classes"] = int(np.sum(sE & sO))
    rec["dims"]["reading_rows_no_class"] = int(np.sum(~sE & ~sO))

    e1c, e2c = {}, {}

    def getE1(d, cfg):
        if (d, cfg) not in e1c:
            e1c[(d, cfg)] = E1(m0, d, cfg)
        return e1c[(d, cfg)]

    def getE2(maps, d, cfg):
        key = (maps.path, d, cfg)
        if key not in e2c:
            e2c[key] = E2(maps, d, cfg)
        return e2c[key]

    tikD = getE2(me, "pi2", "D")
    truths = make_truths(me, tikD)
    rD, xadv = adversarial(getE1("pi2", "D"), tikD)
    rA, xadvA = adversarial(getE1("pi2", "A"), getE2(me, "pi2", "A"))
    truths["T_adv"] = xadv
    truths["T_advA"] = xadvA
    i8c, i8s = me.index("E", "P", "cos", 8), me.index("O", "P", "sin", 8)
    if mode == "R":
        x8 = np.zeros(len(me.labels))
        x8[i8c] = 1 / me.wts[i8c]
        truths["T_L8"] = x8
        truths["T_sm+L8"] = truths["T_sm"] + x8
    rec["E1_model_error_constant"] = {"D": rD, "A": rA, "A_times_eps": rA * EPS}
    weak = truths.pop("_weak_D")
    rec["truth_info"] = {}
    for name, x in truths.items():
        e = (me.wts * x) ** 2
        e = e / e.sum()
        rec["truth_info"][name] = {"H3": float(np.linalg.norm(me.wts * x)),
                                   "P_fraction_H3": float(e[me.comp == "P"].sum()),
                                   "k_centroid_H3": float((e * me.k).sum()),
                                   "H3_share_k_le_2": float(e[me.k <= 2].sum()),
                                   "defect": float(me.defect @ x)}
    rec["weak_D_direction"] = {"gain_H3": float(np.linalg.norm(me.A("pi2", "D") @ weak)),
                               "speed_H2": float(np.linalg.norm(me.M @ weak)),
                               "P_fraction_H3": float(((me.wts * weak) ** 2)[me.comp == "P"].sum()
                                                      / np.sum((me.wts * weak) ** 2))}

    if mode == "R":
        settings = [("R_pi2", me, "pi2", "pi2", me), ("R_true", me, "z84", "z84", me), ("R_pi2est", me, "z84", "pi2", me)]
        if m2 is not None:
            settings += [("R2_pi2", m2, "pi2", "pi2", m2), ("R2_true", m2, "z84", "z84", m2),
                         ("R2_pi2est", m2, "z84", "pi2", m2)]
        # exact-kernel control: the k = 8 longitudinal reading of the eps = 0 map, per unit H^3
        A0p, A0z = m0.A("pi2", "D"), m0.A("z84", "D")
        rec["kernel_control_k8"] = {
            "eps0_reading_perH3_pi2": [float(np.linalg.norm(A0p[:, i]) / m0.wts[i]) for i in (i8c, i8s)],
            "eps0_reading_perH3_d84": [float(np.linalg.norm(A0z[:, i]) / m0.wts[i]) for i in (i8c, i8s)],
            "eps1e-4_reading_perH3_d84_D": [float(np.linalg.norm(me.A("z84", "D")[:, i]) / me.wts[i]) for i in (i8c, i8s)],
            "eps1e-4_reading_perH3_d84_A": [float(np.linalg.norm(me.A("z84", "A")[:, i]) / me.wts[i]) for i in (i8c, i8s)],
            "speed_perH3": [float(np.linalg.norm(me.M[:, i]) / me.wts[i]) for i in (i8c, i8s)],
            "d84": me.meta["delays"]["z84"]}
        # delay window around pi/2: constants of the eps-map in D and A
        win = []
        for dn, dv_ in sorted(me.meta["delays"].items(), key=lambda kv: kv[1]):
            if not dn.startswith("pi2"):
                continue
            row = {"delay": dn, "delta": dv_ - math.pi / 2}
            for cfg in ("D", "A"):
                tk = E2(me, dn, cfg)
                Sw = np.intersect1d(supp["W"], np.arange(mD) if cfg == "D" else rowsA)
                L0w = (tk.B / tk.s) @ tk.U.T
                row[cfg] = {"C_v": tk.info["C_v"], "C_vel_H2": tk.info["C_vel_H2"], "s_min": tk.info["s_min"],
                            "E2_0_rms_pred_W": float(np.linalg.norm(L0w[:, Sw]) / math.sqrt(len(supp["W"])))}
            row["ratio_A_over_D"] = row["A"]["C_v"] / row["D"]["C_v"]
            win.append(row)
        rec["delay_window"] = win
    else:
      settings = [("S1", me, "pi2", "pi2", me),
                ("S2_pi2+1e-4", me, "pi2p1e-4", "pi2", me), ("S2_pi2+1e-3", me, "pi2p1e-3", "pi2", me),
                ("S2_d*", me, "zs2", "pi2", me), ("S2_d*+1e-3", me, "zs2p1e-3", "pi2", me),
                ("C2_pi2+1e-4", me, "pi2p1e-4", "pi2p1e-4", me), ("C2_pi2+1e-3", me, "pi2p1e-3", "pi2p1e-3", me),
                ("C2_d*", me, "zs2", "zs2", me), ("C2_d*+1e-3", me, "zs2p1e-3", "zs2p1e-3", me),
                ("PC_pi4", me, "pi4", "pi4", me)]
      if m2 is not None:
        settings += [("S3", m2, "pi2", "pi2", m2), ("S3_E2_on_single_harmonic_map", m2, "pi2", "pi2", me)]

    tmaps = None
    if truth_maps:
        tmaps = np.load(truth_maps, allow_pickle=False)
        tmeta = json.loads(str(tmaps["meta"]))
        inputs["truth_maps"] = {truth_maps: sha(truth_maps)}

    rows, wc_rows, bias_rows, sstar_rows, crime_rows = [], [], [], [], []
    ncache = {}
    dval = me.meta["delays"]
    ESTS = ("E1", "E2_DP", "E2_0", "E2_DPr")
    for (sname, dmaps, ddat, dest, emaps) in settings:
        # the two-harmonic background has its own momentum constraint: truths are re-projected onto it
        tr_set = {nm: (project_admissible(dmaps, x) if dmaps is not me else x) for nm, x in truths.items()}
        for cfg in ("D", "A"):
            G0 = getE1(dest, cfg)
            tik = getE2(emaps, dest, cfg)
            rows_cfg = np.arange(mD) if cfg == "D" else rowsA
            Adat = dmaps.A(ddat, cfg)
            ADdat = dmaps.A(ddat, "D")
            Sw = np.intersect1d(supp["W"], rows_cfg)
            idx = np.searchsorted(rows_cfg, Sw)
            L0 = (tik.B / tik.s) @ tik.U.T
            wc = {"setting": sname, "cfg": cfg, "d_data": ddat, "d_est": dest,
                  "E1_WC": float(np.linalg.svd(G0.G[:, idx], compute_uv=False)[0]),
                  "E2_0_WC": float(np.linalg.svd(L0[:, idx], compute_uv=False)[0]),
                  "E2_0_velocity_WC_H3": float(np.linalg.svd((tik.wts[:, None] * (tik.X / tik.s)) @ tik.U.T[:, idx],
                                                             compute_uv=False)[0]),
                  "E2_0_velocity_WC_H2": float(np.linalg.svd((tik.wH2[:, None] * (tik.X / tik.s)) @ tik.U.T[:, idx],
                                                             compute_uv=False)[0]),
                  "C_v_est_map": tik.info["C_v"], "C_vel_H3_est_map": tik.info["C_vel_H3"],
                  "C_vel_H2_est_map": tik.info["C_vel_H2"], "s_min_est_map": tik.info["s_min"],
                  "E1_info": G0.info}
            qin = {}
            for nt in ("W", "BL"):
                S_ = np.intersect1d(supp[nt], rows_cfg)
                ii = np.searchsorted(rows_cfg, S_)
                wc[f"E1_rms_pred_{nt}"] = float(np.linalg.norm(G0.G[:, ii]) / math.sqrt(len(supp[nt])))
                wc[f"E2_0_rms_pred_{nt}"] = float(np.linalg.norm(L0[:, ii]) / math.sqrt(len(supp[nt])))
                # expected share of the configuration's own noise energy that lies in the range (for E2_DPr)
                qin[nt] = float(np.linalg.norm(tik.U[ii, :]) ** 2 / len(ii))
                wc[f"range_share_of_noise_energy_{nt}"] = qin[nt]
            wc_rows.append(wc)
            for tname, x in tr_set.items():
                yD = ADdat @ x
                y = Adat @ x
                v = dmaps.M @ x
                vn = float(np.linalg.norm(v))
                yDn_own = float(np.linalg.norm(yD))
                yDn = float(np.linalg.norm(dmaps.A("pi2", "D") @ x)) if mode == "R" else yDn_own
                b1 = G0(y[:, None])[:, 0] - v
                v20, x20 = tik.solve(y[:, None], np.array([0.0]))
                b20 = v20[:, 0] - v
                beta = tik.U.T @ y
                incompat_exact = float(np.linalg.norm(y - tik.U @ beta) / np.linalg.norm(y))
                brow = {"setting": sname, "cfg": cfg, "truth": tname, "K": K, "v_H2": vn,
                        "y_cfg": float(np.linalg.norm(y)), "y_D": yDn, "speed_to_reading": vn / float(np.linalg.norm(y)),
                        "E1_bias_rel": float(np.linalg.norm(b1) / vn),
                        "E1_bias_over_y": float(np.linalg.norm(b1) / np.linalg.norm(y)),
                        "E2_0_bias_rel": float(np.linalg.norm(b20) / vn),
                        "E2_0_velocity_err_rel_H3": float(np.linalg.norm(tik.wts * (x20[:, 0] - x))
                                                          / np.linalg.norm(tik.wts * x)),
                        "exact_data_out_of_range_share": incompat_exact, "y_D_own": yDn_own,
                        "noise_reference_y_D": yDn,
                        "k8_long_H3_share": float(np.sum((me.wts[[i8c, i8s]] * x[[i8c, i8s]]) ** 2)
                                                  / np.sum((me.wts * x) ** 2)),
                        "k8_long_speed_share": float(np.linalg.norm(dmaps.M[:, [i8c, i8s]] @ x[[i8c, i8s]]) / vn)}
                if dest != ddat:
                    A0d = m0.A(ddat, cfg)
                    b0 = G0(A0d @ x) - m0.M @ x
                    brow["E1_bias_rel_eps0_maps"] = float(np.linalg.norm(b0) / np.linalg.norm(m0.M @ x))
                    vp = dist_formula_bias(m0, x, dval[ddat], dval[dest])
                    brow["distance_formula_bias_rel"] = float(np.linalg.norm(vp) / np.linalg.norm(m0.M @ x))
                bias_rows.append(brow)
                for nt, tid in NOISE_TYPES.items():
                    rms_lists = {e: [] for e in ESTS}
                    for li, sig in enumerate(LEVELS):
                        if sig == 0.0:
                            for est, b in (("E1", b1), ("E2_DP", b20), ("E2_0", b20), ("E2_DPr", b20)):
                                r = float(np.linalg.norm(b) / vn)
                                rms_lists[est].append(r)
                                rows.append({"K": K, "setting": sname, "d_data": ddat, "d_est": dest, "cfg": cfg,
                                             "truth": tname, "estimator": est, "noise": nt, "sigma": 0.0,
                                             "rms_rel": r, "se_rms_rel": 0.0, "kind": "compatible_exact"})
                            continue
                        if (nt, li) not in ncache:
                            ncache[(nt, li)] = np.stack([unit_noise(mD, supp[nt], tid, li, j) for j in range(NDRAW)],
                                                        axis=1)
                        U_ = ncache[(nt, li)]
                        etaD = sig * yDn * U_
                        eta = etaD[rows_cfg]
                        en = np.linalg.norm(eta, axis=0)
                        Y = y[:, None] + eta
                        out = {}
                        # E1
                        ve1 = G0(Y)
                        ne1 = G0(eta)
                        out["E1"] = (np.linalg.norm(ve1 - v[:, None], axis=0), np.linalg.norm(b1[:, None] + ne1, axis=0),
                                     np.linalg.norm(ne1, axis=0))
                        # E2 with Morozov's principle (pre-registered)
                        alpha, infe, rperp = tik.dp_alpha(Y, en)
                        vdp, xdp = tik.solve(Y, alpha)
                        vb, _ = tik.solve(np.repeat(y[:, None], NDRAW, axis=1), alpha)
                        vn_, _ = tik.solve(eta, alpha)
                        out["E2_DP"] = (np.linalg.norm(vdp - v[:, None], axis=0),
                                        np.linalg.norm(vb - v[:, None] + vn_, axis=0), np.linalg.norm(vn_, axis=0))
                        # E2_0
                        v0, x0 = tik.solve(Y, np.zeros(NDRAW))
                        n0, _ = tik.solve(eta, np.zeros(NDRAW))
                        out["E2_0"] = (np.linalg.norm(v0 - v[:, None], axis=0),
                                       np.linalg.norm(b20[:, None] + n0, axis=0), np.linalg.norm(n0, axis=0))
                        # E2 with the in-range discrepancy (post hoc variant)
                        alr = tik.dpr_alpha(Y, TAU * math.sqrt(qin[nt]) * en)
                        vr, xr = tik.solve(Y, alr)
                        vbr, _ = tik.solve(np.repeat(y[:, None], NDRAW, axis=1), alr)
                        vnr, _ = tik.solve(eta, alr)
                        out["E2_DPr"] = (np.linalg.norm(vr - v[:, None], axis=0),
                                         np.linalg.norm(vbr - v[:, None] + vnr, axis=0), np.linalg.norm(vnr, axis=0))
                        beta_eta = tik.U.T @ eta
                        share_perp = np.linalg.norm(eta - tik.U @ beta_eta, axis=0) / en
                        velH3 = {"E2_DP": np.linalg.norm(tik.wts[:, None] * (xdp - x[:, None]), axis=0),
                                 "E2_0": np.linalg.norm(tik.wts[:, None] * (x0 - x[:, None]), axis=0),
                                 "E2_DPr": np.linalg.norm(tik.wts[:, None] * (xr - x[:, None]), axis=0)}
                        velH2_0 = np.linalg.norm(tik.wH2[:, None] * (x0 - x[:, None]), axis=0)
                        for est in ESTS:
                            e, lin, nz = out[est]
                            sm = summarize(e, en, vn)
                            row = {"K": K, "setting": sname, "d_data": ddat, "d_est": dest, "cfg": cfg, "truth": tname,
                                   "estimator": est, "noise": nt, "sigma": sig, "kind": "noisy", **sm,
                                   "amp_noise_rms": float(np.sqrt(np.mean((nz / en) ** 2))),
                                   "amp_noise_max": float(np.max(nz / en)),
                                   "noise_norm_over_yD": float(np.mean(en) / yDn),
                                   "max_rel_diff_vs_linear_prediction": float(np.max(np.abs(e - lin)
                                                                                     / np.maximum(lin, 1e-300)))}
                            if est in velH3:
                                row["velocity_err_H3_rms_rel"] = float(np.sqrt(np.mean(velH3[est] ** 2))
                                                                       / np.linalg.norm(tik.wts * x))
                            if est == "E2_DP":
                                row["alpha_median"] = float(np.median(alpha))
                                row["alpha_range"] = [float(np.min(alpha)), float(np.max(alpha))]
                                row["dp_infeasible_draws"] = int(np.sum(infe))
                            if est == "E2_DPr":
                                row["alpha_median"] = float(np.median(alr))
                            if est == "E2_0":
                                row["velocity_err_H3_amp_rms"] = float(np.sqrt(np.mean((velH3["E2_0"] / en) ** 2)))
                                row["velocity_err_H2_amp_rms"] = float(np.sqrt(np.mean((velH2_0 / en) ** 2)))
                                row["velocity_err_H3_amp_max"] = float(np.max(velH3["E2_0"] / en))
                            if est in ("E1", "E2_0"):
                                Lop = G0.G if est == "E1" else L0
                                b = b1 if est == "E1" else b20
                                S_ = np.intersect1d(supp[nt], rows_cfg)
                                ii = np.searchsorted(rows_cfg, S_)
                                fro2 = np.linalg.norm(Lop[:, ii]) ** 2 / len(supp[nt])
                                pred = math.sqrt(np.linalg.norm(b) ** 2 + (sig * yDn) ** 2 * fro2)
                                row["pred_rms_rel"] = pred / vn
                                row["z_vs_pred"] = (sm["rms_rel"] - pred / vn) / max(sm["se_rms_rel"], 1e-300)
                            row["noise_share_out_of_range_mean"] = float(np.mean(share_perp))
                            rms_lists[est].append(sm["rms_rel"])
                            rows.append(row)
                        if tmaps is not None and sname == "S1" and tname in tmeta["names"]:
                            j = tmeta["names"].index(tname)
                            blocks = [wvec_trunc(tmaps[f"X_{ddat}_OP"][j:j + 1], 4, L),
                                      wvec_trunc(tmaps[f"X_{ddat}_OQ"][j:j + 1], 4, L),
                                      wvec_trunc(tmaps[f"X_{ddat}_Rc"][j:j + 1], 3, L)]
                            if cfg == "D":
                                blocks += [wvec_trunc(tmaps[f"X_{ddat}_Ra"][j:j + 1], 3, L),
                                           tmaps[f"X_{ddat}_Lc"][j:j + 1][:, None]]
                            yi = np.concatenate(blocks, axis=1)[0][me.mask(cfg)]
                            vi = wvec_trunc(tmaps["X_end_v"][j:j + 1], 2, L)[0]
                            Yi = yi[:, None] + eta
                            ei1 = np.linalg.norm(G0(Yi) - vi[:, None], axis=0)
                            ai, _, _ = tik.dp_alpha(Yi, en)
                            ei2 = np.linalg.norm(tik.solve(Yi, ai)[0] - vi[:, None], axis=0)
                            ei0 = np.linalg.norm(tik.solve(Yi, np.zeros(NDRAW))[0] - vi[:, None], axis=0)
                            crime_rows.append({"K": K, "cfg": cfg, "truth": tname, "noise": nt, "sigma": sig,
                                               "readings_rel_diff": float(np.linalg.norm(yi - y) / np.linalg.norm(y)),
                                               "speed_rel_diff": float(np.linalg.norm(vi - v) / vn),
                                               "E1_max_rel_err_change": float(np.max(np.abs(ei1 - out["E1"][0])
                                                                                     / out["E1"][0])),
                                               "E2_DP_max_rel_err_change": float(np.max(np.abs(ei2 - out["E2_DP"][0])
                                                                                        / out["E2_DP"][0])),
                                               "E2_0_max_rel_err_change": float(np.max(np.abs(ei0 - out["E2_0"][0])
                                                                                       / out["E2_0"][0]))})
                    for est, lst in rms_lists.items():
                        ss = sigma_star(LEVELS, lst, lst[0])
                        sstar_rows.append({"K": K, "setting": sname, "cfg": cfg, "truth": tname, "estimator": est,
                                           "noise": nt, "bias_rel": lst[0], "sigma_star": ss})
        print(json.dumps({"setting": sname, "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    rec["estimators"] = {"E1": [dict(v.info) for v in e1c.values()],
                         "E2": [dict(v.info, maps=os.path.basename(k[0])) for k, v in e2c.items()]}
    rec["worst_case"] = wc_rows
    rec["exact_data"] = bias_rows
    rec["sigma_star"] = sstar_rows
    rec["inverse_crime"] = crime_rows
    rec["wall_s"] = time.time() - t0
    json.dump({"summary": rec, "rows": rows}, open(f"{prefix}.json", "w"), indent=1, default=float)
    cols = ["K", "setting", "d_data", "d_est", "cfg", "truth", "estimator", "noise", "sigma", "kind", "rms_rel",
            "se_rms_rel", "pred_rms_rel", "z_vs_pred", "amp_rms", "amp_max", "amp_noise_rms", "amp_noise_max",
            "noise_share_out_of_range_mean",
            "alpha_median", "dp_infeasible_draws", "velocity_err_H3_amp_rms", "velocity_err_H2_amp_rms",
            "max_rel_diff_vs_linear_prediction"]
    with open(f"{prefix}.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join("" if r.get(c) is None else (f"{r[c]:.6e}" if isinstance(r.get(c), float) else str(r[c]))
                              for c in cols) + "\n")
    print(json.dumps({"saved": prefix, "wall_s": rec["wall_s"]}), flush=True)


T1_SCR = "/mnt/linux-research/research-scratch/2026-11-26_gowdy_v3/t1"


def extra(out):
    """eps-scaling of E1's model bias at pi/2 (K = 64, n = 192) and the basis inputs that carry it."""
    t0 = time.time()
    m0 = Maps(f"{SCR}/maps_e0_eta0_K64.npz")
    files = [(1e-4, f"{SCR}/maps_e1e-4_eta0_K64.npz")] + [(float(e), f"{T1_SCR}/maps_e{e}_K64.npz")
                                                          for e in ("3e-4", "1e-3", "3e-3")]
    g = {cfg: E1(m0, "pi2", cfg) for cfg in ("D", "A")}
    res = {"doc": extra.__doc__, "eps_scaling": [], "inputs": {}}
    for eps, p in files:
        me = Maps(p)
        res["inputs"][p] = sha(p)
        tik = {cfg: E2(me, "pi2", cfg) for cfg in ("D", "A")}
        tr = make_truths(me, tik["D"])
        row = {"eps": eps, "file": os.path.basename(p)}
        for nm in ("T_L2", "T_sm"):
            x = tr[nm]
            for cfg in ("D", "A"):
                y = me.A("pi2", cfg) @ x
                v = me.M @ x
                b = g[cfg].G @ y - v
                row[f"{nm}_{cfg}_bias_rel"] = float(np.linalg.norm(b) / np.linalg.norm(v))
                row[f"{nm}_{cfg}_bias_over_y"] = float(np.linalg.norm(b) / np.linalg.norm(y))
        for cfg in ("D", "A"):
            row[f"model_error_const_{cfg}"] = adversarial(g[cfg], tik[cfg])[0]
            row[f"C_v_{cfg}"] = tik[cfg].info["C_v"]
        res["eps_scaling"].append(row)
        print(json.dumps(row), flush=True)
    es = res["eps_scaling"]
    expo = {}
    for key in ("T_sm_D_bias_rel", "T_L2_D_bias_rel", "model_error_const_D", "model_error_const_A", "T_sm_A_bias_rel"):
        expo[key] = [float(math.log(es[i + 1][key] / es[i][key]) / math.log(es[i + 1]["eps"] / es[i]["eps"]))
                     for i in range(len(es) - 1)]
    res["local_exponents"] = expo
    me = Maps(files[0][1])
    R = g["D"].G @ me.A("pi2", "D") - me.M
    A = me.A("pi2", "D")
    per = []
    for j, lab in enumerate(me.labels):
        bj = float(np.linalg.norm(R[:, j]))
        per.append({"label": "".join(str(t) for t in lab), "bias_perH3": bj / me.wts[j],
                    "bias_over_reading": bj / float(np.linalg.norm(A[:, j])),
                    "speed_perH3": float(np.linalg.norm(me.M[:, j]) / me.wts[j])})
    res["per_mode_top_bias_perH3"] = sorted(per, key=lambda r: -r["bias_perH3"])[:10]
    res["per_mode_top_bias_over_reading"] = sorted(per, key=lambda r: -r["bias_over_reading"])[:10]
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"saved": out, "local_exponents": expo, "wall_s": res["wall_s"]}), flush=True)


def calib(K, out):
    """Delay self-calibration at d_{8,4}: the candidate delay with the smallest alpha = 0 residual (configuration D)."""
    t0 = time.time()
    p = f"{SCR}/mapsC_e1e-4_eta0_K{K}.npz"
    me = Maps(p)
    dl = me.meta["delays"]
    names = sorted(dl, key=lambda n: dl[n])
    tiks = {n: E2(me, n, "D") for n in names}
    truths = make_truths(me, tiks["pi2"])
    truths.pop("_weak_D")
    i8 = me.index("E", "P", "cos", 8)
    x8 = np.zeros(len(me.labels))
    x8[i8] = 1 / me.wts[i8]
    truths = {"T_L2": truths["T_L2"], "T_sm": truths["T_sm"], "T_L8": x8, "T_sm+L8": truths["T_sm"] + x8}
    fD = me.freq("D")
    mD = len(fD)
    suppW = np.nonzero(fD <= K)[0]
    res = {"doc": calib.__doc__, "maps": {p: sha(p)}, "candidates": {n: dl[n] - dl["c0"] for n in names},
           "C_v_by_candidate": {n: tiks[n].info["C_v"] for n in names}, "rows": []}
    for tname, x in truths.items():
        y = me.A("c0", "D") @ x
        v = me.M @ x
        vn = float(np.linalg.norm(v))
        yref = float(np.linalg.norm(me.A("pi2", "D") @ x))
        for li, sig in enumerate(LEVELS):
            if sig == 0.0:
                Y = y[:, None]
            else:
                Y = y[:, None] + sig * yref * np.stack([unit_noise(mD, suppW, 1, li, j) for j in range(NDRAW)], axis=1)
            nd = Y.shape[1]
            R = np.zeros((len(names), nd))
            for i, n in enumerate(names):
                tk = tiks[n]
                R[i] = np.linalg.norm(Y - tk.U @ (tk.U.T @ Y), axis=0)
            pick = np.argmin(R, axis=0)
            vcal = np.stack([tiks[names[pick[j]]].solve(Y[:, j:j + 1], np.zeros(1))[0][:, 0] for j in range(nd)], axis=1)
            vtrue = tiks["c0"].solve(Y, np.zeros(nd))[0]
            vpi2 = tiks["pi2"].solve(Y, np.zeros(nd))[0]
            err = lambda V: float(np.sqrt(np.mean(np.sum((V - v[:, None]) ** 2, axis=0))) / vn)
            off = np.array([dl[names[k]] - dl["c0"] for k in pick])
            row = {"truth": tname, "sigma": sig, "frac_true_delay": float(np.mean(off == 0)),
                   "median_abs_offset": float(np.median(np.abs(off))), "max_abs_offset": float(np.max(np.abs(off))),
                   "rms_rel_E2_cal": err(vcal), "rms_rel_E2_0_true": err(vtrue), "rms_rel_E2_0_pi2": err(vpi2)}
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)


def offgrid_truths(out):
    """The calibration truths (T_L2, T_sm, T_L8, T_sm+L8) of the K = 64 basis, as velocity Fourier coefficients."""
    me = Maps(f"{SCR}/maps_e1e-4_eta0_K64.npz")
    tr = make_truths(me, E2(me, "pi2", "D"))
    i8 = me.index("E", "P", "cos", 8)
    x8 = np.zeros(len(me.labels))
    x8[i8] = 1 / me.wts[i8]
    tr = {"T_L2": tr["T_L2"], "T_sm": tr["T_sm"], "T_L8": x8, "T_sm+L8": tr["T_sm"] + x8}
    names = list(tr)
    cP = np.zeros((len(names), me.K + 1), complex)
    cQ = np.zeros((len(names), me.K + 1), complex)
    for i, nm in enumerate(names):
        cP[i], cQ[i] = coeff_to_hat(me, tr[nm], me.K)
    np.savez(out, fP_hat=cP, fQ_hat=cQ, names=np.array(names), x=np.stack([tr[n] for n in names]))
    print(json.dumps({"saved": out, "names": names, "sha256": sha(out)}))


def offgrid(maps_path, truth_path, out):
    """Off-grid true delays, truth from an independent integration (grid 2N, tighter tolerances); the model is the K = 64
    basis map on a candidate grid that excludes the true delay. Estimators: E2_0 at the true delay (known-delay control),
    at the best candidate (grid), and at the parabolic minimum of the residual with the readings matrix interpolated
    quadratically in the delay (refined); for truths near d_{8,4} also E2_0 with pi/2 supplied."""
    t0 = time.time()
    me = Maps(maps_path)
    tm = np.load(truth_path, allow_pickle=False)
    tmeta = json.loads(str(tm["meta"]))
    dl = me.meta["delays"]
    L = me.L
    mask = me.mask("D")
    fD = me.freq("D")
    mD = len(fD)
    suppW = np.nonzero(fD <= me.K)[0]
    clusters = {"d84": sorted([n for n in dl if n.startswith("a")], key=lambda n: dl[n]),
                "pi2": sorted([n for n in dl if n.startswith("p")], key=lambda n: dl[n])}
    trues = {"t84a": "d84", "t84b": "d84", "tpia": "pi2", "tpib": "pi2"}
    need = set(clusters["d84"]) | set(clusters["pi2"]) | set(trues)
    tiks = {n: E2(me, n, "D") for n in need}
    Qw, Rw = np.linalg.qr(me.wts[:, None] * me.N)
    Tm = me.N @ np.linalg.inv(Rw)
    MT = me.M @ Tm
    Aw = {n: me.A(n, "D") @ Tm for n in need}

    def tread(j, dname):
        blocks = [wvec_trunc(tm[f"X_{dname}_OP"][j:j + 1], 4, L), wvec_trunc(tm[f"X_{dname}_OQ"][j:j + 1], 4, L),
                  wvec_trunc(tm[f"X_{dname}_Rc"][j:j + 1], 3, L), wvec_trunc(tm[f"X_{dname}_Ra"][j:j + 1], 3, L),
                  tm[f"X_{dname}_Lc"][j:j + 1][:, None]]
        return np.concatenate(blocks, axis=1)[0][mask]

    res = {"doc": offgrid.__doc__, "inputs": {maps_path: sha(maps_path), truth_path: sha(truth_path)},
           "truth_integration": {k: tmeta[k] for k in ("n", "rtol_read", "rtol_field", "tau_end")},
           "model": {"K": me.K, "n": me.n, "rtol_read": me.meta["rtol_read"], "rtol_field": me.meta["rtol_field"]},
           "true_delays": {t: {"delay": dl[t], "offset_from_cluster_centre": dl[t] - dl[clusters[c][len(clusters[c]) // 2]],
                               "cluster": c} for t, c in trues.items()},
           "candidates": {c: {n: dl[n] for n in v} for c, v in clusters.items()}, "rows": []}
    names = tmeta["names"]
    for j, tname in enumerate(names):
        vt = wvec_trunc(tm["X_end_v"][j:j + 1], 2, L)[0]
        vn = float(np.linalg.norm(vt))
        yref = float(np.linalg.norm(tread(j, "pi2")))
        for tdel, cl in trues.items():
            cand = clusters[cl]
            dc = np.array([dl[n] for n in cand])
            dtrue = dl[tdel]
            y = tread(j, tdel)
            for li, sig in enumerate(LEVELS):
                if sig == 0.0:
                    Y = y[:, None]
                else:
                    Y = y[:, None] + sig * yref * np.stack([unit_noise(mD, suppW, 1, li, k) for k in range(NDRAW)], axis=1)
                nd = Y.shape[1]
                R2 = np.zeros((len(cand), nd))
                for i, n in enumerate(cand):
                    tk = tiks[n]
                    R2[i] = np.sum((Y - tk.U @ (tk.U.T @ Y)) ** 2, axis=0)
                pick = np.argmin(R2, axis=0)
                vk = tiks[tdel].solve(Y, np.zeros(nd))[0]
                vg = np.stack([tiks[cand[pick[k]]].solve(Y[:, k:k + 1], np.zeros(1))[0][:, 0] for k in range(nd)], axis=1)
                vr = np.zeros_like(vg)
                dref = np.zeros(nd)
                for k in range(nd):
                    i0 = min(max(pick[k] - 1, 0), len(cand) - 3)
                    idx3 = [i0, i0 + 1, i0 + 2]
                    xs = dc[idx3]
                    h = xs[2] - xs[0]
                    u = (xs - xs[1]) / h
                    co = np.polyfit(u, R2[idx3, k], 2)
                    if co[0] > 0:
                        uv = -co[1] / (2 * co[0])
                        uv = min(max(uv, u[0]), u[2])
                    else:
                        uv = u[int(np.argmin(R2[idx3, k]))]
                    dh = xs[1] + uv * h
                    dref[k] = dh
                    lag = [np.prod([(dh - xs[m]) / (xs[i] - xs[m]) for m in range(3) if m != i]) for i in range(3)]
                    Ah = sum(lag[i] * Aw[cand[idx3[i]]] for i in range(3))
                    z = np.linalg.lstsq(Ah, Y[:, k], rcond=None)[0]
                    vr[:, k] = MT @ z
                err = lambda V: float(np.sqrt(np.mean(np.sum((V - vt[:, None]) ** 2, axis=0))) / vn)
                dg = dc[pick] - dtrue
                dr = dref - dtrue
                row = {"truth": tname, "true_delay": tdel, "cluster": cl, "sigma": sig,
                       "rms_rel_known": err(vk), "rms_rel_grid": err(vg), "rms_rel_refined": err(vr),
                       "ratio_grid_over_known": err(vg) / err(vk), "ratio_refined_over_known": err(vr) / err(vk),
                       "delay_err_grid_rms": float(np.sqrt(np.mean(dg ** 2))), "delay_err_refined_rms": float(np.sqrt(np.mean(dr ** 2))),
                       "delay_err_refined_median_abs": float(np.median(np.abs(dr))),
                       "grid_picks": {cand[i]: int(np.sum(pick == i)) for i in np.unique(pick)}}
                if cl == "d84":
                    row["rms_rel_pi2_supplied"] = err(tiks[clusters["pi2"][len(clusters["pi2"]) // 2]].solve(Y, np.zeros(nd))[0])
                res["rows"].append(row)
                print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items() if k != "grid_picks"}),
                      flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)


def write_truths(K, out):
    me = Maps(f"{SCR}/maps_e1e-4_eta0_K{K}.npz")
    m0 = Maps(f"{SCR}/maps_e0_eta0_K{K}.npz")
    tikD = E2(me, "pi2", "D")
    tr = make_truths(me, tikD)
    tr.pop("_weak_D")
    g = E1(m0, "pi2", "D")
    _, tr["T_adv"] = adversarial(g, tikD)
    _, tr["T_advA"] = adversarial(E1(m0, "pi2", "A"), E2(me, "pi2", "A"))
    names = list(tr)
    cP = np.zeros((len(names), K + 1), complex)
    cQ = np.zeros((len(names), K + 1), complex)
    for i, nm in enumerate(names):
        cP[i], cQ[i] = coeff_to_hat(me, tr[nm], K)
    np.savez(out, fP_hat=cP, fQ_hat=cQ, names=np.array(names))
    print(json.dumps({"saved": out, "names": names, "sha256": sha(out)}))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "truths":
        write_truths(int(a[2]), a[3])
    elif a[1] == "study":
        study(int(a[2]), a[3], a[4] if len(a) > 4 and a[4] != "-" else None)
    elif a[1] == "studyR":
        study(int(a[2]), a[3], None, mode="R")
    elif a[1] == "extra":
        extra(a[2])
    elif a[1] == "calib":
        calib(int(a[2]), a[3])
    elif a[1] == "offgrid_truths":
        offgrid_truths(a[2])
    elif a[1] == "offgrid":
        offgrid(a[2], a[3], a[4])
