"""Route 3.3: demodulated sideband cutoff J versus input bandwidth K_in, against a direct full-grid calculation.

Background: v1 Experiment 5's driver family (low_velocity_tail.tex), a = 1: P = eps cos(w th), Q = eps sin(w th),
P_t = -v/a, Q_t = 0 (default eps = 2.5e-4, w = 1, v = 0.36), evolved numerically with the perturbations.
Perturbations: unit frame velocities f_P = e^{ik th} or f_Q = e^{ik th} (dQ_t = e^{-P} f_Q), carriers |k| <= K_in.
Channels (Experiment 3/5 normalization, c = a + d): OP, OQ = sqrt(c/a)<m>(dP, e^P dQ)(c)_m;
Rc = sqrt(c/a)/(2c) dlambda_theta(c)_m (m != 0); Ra = dlambda_theta(a)_m / (2a); Lc = sqrt(c/a)/(2c) dLambda(c) (mean
change, common anchor); defect = Ra_0 (the momentum constraint row). Defaults reproduce the driver family (a = 1).

Direct calculation: the whole circle on n points (no demodulation), binary128 (numpy longdouble) or float64, fixed-step
GBS. Demodulated cutoff J is emulated exactly on the same grid: every right-hand side and the state are projected onto the
physical modes k + j, |j| <= J, of each carrier (and the background onto |m| <= J), which is the Galerkin system that
Experiment 5's demodulated solver integrates with mask |j| <= J. Its zero-frequency (mean) row for a carrier k with
|k| > J is therefore exactly zero; that is the v1 mask defect at J = 8.

usage: python -B sideband_check.py OUT_JSON [eps=2.5e-4] [w=1] [v=0.36] [K_in=16] [n=128] [d=0.02] [prec=ld|f64]
       [a=1.0] [Ph=0.0] [Jmax=24] [refine=1]      (initial data P = Ph + eps cos(w th), Q = eps sin(w th), P_t = -v/a)
"""
import json
import math
import sys
import time

import numpy as np

V1_PHASEB = "/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp5_singular_limit"


def rhs_factory(n, ks, comps, J, rdt, cdt, t_scale):
    m = len(ks)
    kk = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
    ik = (1j * kk).astype(cdt)
    if n % 2 == 0:
        ik[n // 2] = 0
    mk2 = (-(kk.astype(rdt)) ** 2).astype(rdt)
    if J is None:
        maskU = np.ones((m, n), dtype=rdt)
        maskB = np.ones(n, dtype=rdt)
    else:
        maskU = np.array([(np.abs(kk - k) <= J) for k in ks], dtype=rdt)
        maskB = (np.abs(kk) <= J).astype(rdt)
    maskL = np.array([1 if (J is None or abs(k) <= J) else 0 for k in ks], dtype=rdt)

    def projB(f):
        return np.real(np.fft.ifft(maskB * np.fft.fft(f, axis=-1), axis=-1))

    def projU(f):
        return np.fft.ifft(maskU * np.fft.fft(f, axis=-1), axis=-1)

    def rhs(t, y):
        B = y[:4 * n].real.reshape(4, n)
        U = y[4 * n:4 * n + 4 * m * n].reshape(4, m, n)
        P, Pt, Q, Qt = B
        SB = np.fft.fft(np.stack([P, Q]), axis=-1)
        Pth, Qth = np.real(np.fft.ifft(ik * SB, axis=-1))
        Pxx, Qxx = np.real(np.fft.ifft(mk2 * SB, axis=-1))
        E = np.exp(2 * P)
        dB = np.stack([Pt, -Pt / t + Pxx + E * (Qt * Qt - Qth * Qth), Qt, -Qt / t + Qxx - 2 * (Pt * Qt - Pth * Qth)])
        dB = projB(dB)
        p, pt, q, qt = U
        Sp, Sq = np.fft.fft(p, axis=-1), np.fft.fft(q, axis=-1)
        pth, qth = np.fft.ifft(ik * Sp, axis=-1), np.fft.ifft(ik * Sq, axis=-1)
        pxx, qxx = np.fft.ifft(mk2 * Sp, axis=-1), np.fft.ifft(mk2 * Sq, axis=-1)
        ptt = -pt / t + pxx + 2 * E * p * (Qt * Qt - Qth * Qth) + 2 * E * (Qt * qt - Qth * qth)
        qtt = -qt / t + qxx - 2 * (pt * Qt + Pt * qt - pth * Qth - Pth * qth)
        dU = projU(np.stack([pt, ptt, qt, qtt]))
        dl = -t * np.mean(2 * Pt * pt + 2 * Pth * pth + 2 * E * p * (Qt * Qt + Qth * Qth)
                          + 2 * E * (Qt * qt + Qth * qth), axis=-1) * maskL
        return np.concatenate([dB.astype(cdt).ravel(), dU.ravel(), dl])

    return rhs, kk, ik, maskU


def gbs(f, t0, t1, y0, H, levels=8):
    steps = max(1, int(math.ceil(float(abs(t1 - t0) / H) - 1e-12)))
    Hs = (t1 - t0) / steps
    nseq = [2 * (j + 1) for j in range(levels)]
    y = y0.copy()
    for s in range(steps):
        t = t0 + s * Hs
        f0 = f(t, y)
        T = []
        for j, nj in enumerate(nseq):
            h = Hs / nj
            z0, z1 = y, y + h * f0
            for mm in range(1, nj):
                z0, z1 = z1, z0 + 2 * h * f(t + mm * h, z1)
            row = [0.5 * (z0 + z1 + h * f(t + Hs, z1))]
            for q in range(1, j + 1):
                ratio = (nj / nseq[j - q]) ** 2
                row.append(row[q - 1] + (row[q - 1] - T[q - 1]) / (ratio - 1))
            T = row
        y = T[-1]
    return y


def observe(eps, w, v, d, K_in, n, J, precision="ld", levels=8, cfl=0.5, a0=1.0, Ph=0.0):
    rdt, cdt = (np.longdouble, np.clongdouble) if precision == "ld" else (np.float64, np.complex128)
    a = rdt(repr(a0)) if precision == "ld" else float(a0)
    c = a + rdt(repr(d)) if precision == "ld" else a0 + d
    ks, comps = [], []
    for k in range(-K_in, K_in + 1):
        for comp in ("P", "Q"):
            ks.append(k)
            comps.append(comp)
    m = len(ks)
    pi = np.longdouble("3.14159265358979323846264338327950288") if precision == "ld" else math.pi
    th = (2 * pi * np.arange(n, dtype=rdt)) / n
    epsr = rdt(repr(eps))
    P = rdt(repr(Ph)) + epsr * np.cos(w * th)
    Q = epsr * np.sin(w * th)
    Q_input = Q.copy()
    Pt = np.full(n, -rdt(repr(v)) / a, dtype=rdt)
    Qt = np.zeros(n, dtype=rdt)
    U = np.zeros((4, m, n), dtype=cdt)
    for j, (k, comp) in enumerate(zip(ks, comps)):
        ph = np.exp(1j * k * th.astype(cdt))
        if comp == "P":
            U[1, j] = ph
        else:
            U[3, j] = np.exp(-P) * ph
    rhs, kk, ik, maskU = rhs_factory(n, ks, comps, J, rdt, cdt, 1)
    U_input = U.copy()
    P_input = P.copy()
    if J is not None:   # initial state in the Galerkin space, as Experiment 5's projb / projp do
        maskB = (np.abs(kk) <= J)
        P = np.real(np.fft.ifft(maskB * np.fft.fft(P)))
        Q = np.real(np.fft.ifft(maskB * np.fft.fft(Q)))
        U = np.fft.ifft(maskU[None, :, :] * np.fft.fft(U, axis=-1), axis=-1)
    y0 = np.concatenate([np.stack([P, Pt, Q, Qt]).astype(cdt).ravel(), U.ravel(), np.zeros(m, dtype=cdt)])
    H = rdt(cfl) / rdt(n // 2)
    y = gbs(rhs, a, c, y0, H, levels)
    B = y[:4 * n].real.reshape(4, n)
    Uc = y[4 * n:4 * n + 4 * m * n].reshape(4, m, n)
    dLam = y[4 * n + 4 * m * n:]
    Pc, Ptc, Qc, Qtc = B
    SB = np.fft.fft(np.stack([Pc, Qc]), axis=-1)
    Pth, Qth = np.real(np.fft.ifft(ik * SB, axis=-1))
    E = np.exp(2 * Pc)
    p, pt, q, qt = Uc
    pth = np.fft.ifft(ik * np.fft.fft(p, axis=-1), axis=-1)
    qth = np.fft.ifft(ik * np.fft.fft(q, axis=-1), axis=-1)
    dlth_c = -2 * c * (pt * Pth + Ptc * pth + 2 * p * E * Qtc * Qth + E * (qt * Qth + Qtc * qth))
    Pa_th = np.real(np.fft.ifft(ik * np.fft.fft(P_input)))
    Qa_th = np.real(np.fft.ifft(ik * np.fft.fft(Q_input)))
    fP, fQ = U_input[1], np.exp(P_input) * U_input[3]
    dlth_a = -2 * a * (fP * Pa_th + np.exp(P_input) * fQ * Qa_th)
    co = lambda x: np.fft.fft(x, axis=-1) / n
    sq = np.sqrt(c / a)
    wk = np.sqrt(1 + kk.astype(rdt) ** 2)
    out = {"OP": sq * wk * co(p), "OQ": sq * wk * co(np.exp(Pc) * q), "Rc": sq / (2 * c) * co(dlth_c),
           "Ra": co(dlth_a) / (2 * a), "Lc": sq / (2 * c) * dLam}
    out["Rc"][:, kk == 0] = 0      # the derivative of a periodic potential has no mean
    if J is not None:              # Experiment 5 masks every output to offsets |j| <= J (rho_hat included)
        for ch in ("OP", "OQ", "Rc", "Ra"):
            out[ch] = out[ch] * maskU
    out["defect"] = out["Ra"][:, kk == 0][:, 0]
    return out, np.array(ks), np.array(comps), kk


def gains(out, ks, comps, kk, K_in, sets):
    """Smallest singular values on the constraint subspace for carriers |k| <= K_in (float64 SVD of the ld matrices)."""
    sel = np.abs(ks) <= K_in
    res = {}
    for name, chans in sets.items():
        blocks = []
        for ch in chans:
            if ch == "Lc":
                blocks.append(out["Lc"][sel][None, :])
            else:
                blocks.append(out[ch][sel].T)
        A = np.concatenate(blocks, axis=0)
        cons = out["defect"][sel]
        # null space of the constraint row (complex inputs): orthonormal complement of conj(cons)
        cvec = np.conj(cons).astype(np.complex128)
        Qm, _ = np.linalg.qr(np.concatenate([cvec[:, None] / np.linalg.norm(cvec), np.eye(len(cvec))], axis=1))
        N = Qm[:, 1:len(cvec)]
        s = np.linalg.svd(A.astype(np.complex128) @ N, compute_uv=False)
        res[name] = {"smallest": [float(x) for x in s[-3:][::-1]], "largest": float(s[0])}
    return res


def main(out_path, eps=2.5e-4, w=1, v=0.36, K_in=16, n=128, d=0.02, prec="ld", a=1.0, Ph=0.0, Jmax=24, refine=1):
    t0 = time.time()
    d1 = d
    ob = observe

    def observe_(eps_, w_, v_, d_, K_, n_, J_, prec_, cfl=0.5):
        return ob(eps_, w_, v_, d_, K_, n_, J_, prec_, cfl=cfl, a0=a, Ph=Ph)
    sets = {"O1": ("OP", "OQ"), "O2": ("OP", "OQ", "Ra", "Rc"), "O3": ("OP", "OQ", "Ra", "Rc", "Lc")}
    rec = {"background": {"a": a, "P_h(a)": Ph, "eps": eps, "winding": w, "v_star": v, "P_t(a)": -v / a},
           "delay": d1, "K_in": K_in, "n": n, "precision": prec, "sets": {k: list(v_) for k, v_ in sets.items()}}
    full, ks, comps, kk = observe_(eps, w, v, d1, K_in, n, None, prec)
    if refine:
        full2, _, _, _ = observe_(eps, w, v, d1, K_in, 2 * n, None, prec)       # grid refinement
        fullh, _, _, _ = observe_(eps, w, v, d1, K_in, n, None, prec, cfl=0.25)  # step refinement
    else:
        full2, fullh = None, None
    full64 = full if prec == "f64" else observe_(eps, w, v, d1, K_in, n, None, "f64")[0]
    ref = {}
    if refine:
        kk2 = np.fft.fftfreq(2 * n, 1.0 / (2 * n)).round().astype(int)
        idx2 = np.array([np.nonzero(kk2 == q)[0][0] for q in kk])
        for ch in ("OP", "OQ", "Rc", "Ra"):
            ref[ch] = {"grid_2n_max_abs_diff": float(np.max(np.abs(full[ch] - full2[ch][:, idx2]))),
                       "half_step_max_abs_diff": float(np.max(np.abs(full[ch] - fullh[ch]))),
                       "float64_vs_ld_max_abs_diff": float(np.max(np.abs(full[ch] - full64[ch])))}
        for ch in ("Lc", "defect"):
            ref[ch] = {"grid_2n_max_abs_diff": float(np.max(np.abs(full[ch] - full2[ch]))),
                       "half_step_max_abs_diff": float(np.max(np.abs(full[ch] - fullh[ch]))),
                       "float64_vs_ld_max_abs_diff": float(np.max(np.abs(full[ch] - full64[ch])))}
    else:
        for ch in ("OP", "OQ", "Rc", "Ra", "Lc", "defect"):
            ref[ch] = {"float64_vs_ld_max_abs_diff": float(np.max(np.abs(full[ch] - full64[ch])))}
    rec["direct_refinement_checks"] = ref
    # zero-frequency (mean) couplings by carrier, binary128 and float64
    rows = []
    for k in range(0, K_in + 1):
        for comp in ("P", "Q"):
            j = int(np.nonzero((ks == k) & (comps == comp))[0][0])
            rows.append({"k": k, "comp": comp, "Lc_ld": float(abs(full["Lc"][j])), "Lc_f64": float(abs(full64["Lc"][j])),
                         "Lc_ld_grid2n": float(abs(full2["Lc"][j])) if full2 is not None else None,
                         "defect_ld": float(abs(full["defect"][j])),
                         "max_offset_coupling_ld": {str(off): float(max(abs(full[ch][j, kk == k + off][0])
                                                                        for ch in ("OP", "OQ", "Rc")))
                                                    for off in (-k, -1, 1, 4, 8, 9, 12) if abs(k + off) < n // 2}})
    rec["mean_row_by_carrier"] = rows
    print(json.dumps({"mean_row": [(r["k"], r["comp"], "%.3e" % r["Lc_ld"], "%.3e" % r["Lc_f64"]) for r in rows],
                      "t": time.time() - t0}), flush=True)
    # cutoff J emulation (Galerkin projection), compared with the direct calculation
    rec["cutoff"] = {}
    base_gains = {Kg: gains(full, ks, comps, kk, Kg, sets) for Kg in (4, 8, 12, 16) if Kg <= K_in}
    rec["gains_direct"] = base_gains
    for J in (2, 4, 6, 8, 12, 16, 24):
        if J > n // 2 or J > Jmax:
            continue
        outJ, _, _, _ = observe_(eps, w, v, d1, K_in, n, J, prec)
        diff = {ch: float(np.max(np.abs(outJ[ch] - full[ch]))) for ch in ("OP", "OQ", "Rc", "Ra", "Lc", "defect")}
        lc_zero = [int(k) for k in range(K_in + 1) if all(abs(outJ["Lc"][(ks == k)][i]) == 0 for i in range(2))]
        g = {Kg: gains(outJ, ks, comps, kk, Kg, sets) for Kg in (4, 8, 12, 16) if Kg <= K_in}
        weyl = {}
        for Kg in g:
            sel = np.abs(ks) <= Kg
            for name, chans in sets.items():
                num = 0
                for ch in chans:
                    dlt = (outJ[ch] - full[ch])[sel]
                    num += np.sum(np.abs(dlt) ** 2)
                weyl[f"K{Kg}_{name}"] = float(np.sqrt(num))
        dg = {f"K{Kg}_{name}": abs(g[Kg][name]["smallest"][0] - base_gains[Kg][name]["smallest"][0])
              for Kg in g for name in sets}
        rec["cutoff"][str(J)] = {"max_abs_entry_change_vs_direct": diff, "carriers_with_Lc_exactly_zero": lc_zero,
                                 "frobenius_matrix_change_bounds_gain_change": weyl,
                                 "observed_smallest_gain_change_float64": dg}
        print(json.dumps({"J": J, "diff": diff, "Lc_zero_carriers": lc_zero[:3], "t": time.time() - t0}), flush=True)
    # comparison with v1 phase B (J = 8, 24 angles, float64 GBS) on the overlap
    try:
        z = np.load(f"{V1_PHASEB}/obs_d1.npz")
        if abs(float(z["d"]) - d1) < 1e-15 and abs(eps - 2.5e-4) < 1e-18 and w == 1 and abs(v - 0.36) < 1e-15:
            cmp = {}
            for ch in ("OP", "OQ", "Ra", "Rc"):
                worst = 0.0
                for k in range(0, K_in + 1):
                    for ci, comp in enumerate(("P", "Q")):
                        j = int(np.nonzero((ks == k) & (comps == comp))[0][0])
                        for jj in range(17):
                            mm = k + jj - 8
                            if mm == 0 and ch == "Rc":
                                continue
                            mine = full[ch][j, np.nonzero(kk == mm)[0][0]]
                            worst = max(worst, abs(complex(mine) - complex(z[ch][2 * k + ci, jj])))
                cmp[ch] = worst
            lc = []
            for k in range(0, K_in + 1):
                for ci, comp in enumerate(("P", "Q")):
                    j = int(np.nonzero((ks == k) & (comps == comp))[0][0])
                    lc.append({"k": k, "comp": comp, "v1_phaseB": abs(complex(z["Lc"][2 * k + ci])),
                               "direct_ld": float(abs(full["Lc"][j]))})
            rec["v1_phaseB_overlap"] = {"max_abs_entry_difference": cmp, "Lc": lc}
    except FileNotFoundError:
        rec["v1_phaseB_overlap"] = None
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    kw = {}
    for item in sys.argv[2:]:
        key, val = item.split("=")
        kw[key] = int(val) if key in ("w", "K_in", "n", "Jmax", "refine") else (val if key == "prec" else float(val))
    main(sys.argv[1], **kw)
