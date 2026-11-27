"""Route S, S-b: the defect constant Delta of the reduction C_v <= ||G_0|| + Delta on resolved bands, from full maps.

Reduction (DERIVATION_S.md section 7, proved): F_eps u = G_0 Pi_P O_eps u + D_eps u for every admissible u, where
G_0 = F_0 (O_0|_P)^+ is the exact eps = 0 readings-to-speed map (per-mode least squares on the P-channel rows OP, Rc,
Lc), ||G_0|| = sup_k R(k) = R(2) = 24.373748298 (referee, interval-certified), and D_eps = F_eps - G_0 Pi_P O_eps =
(F_eps - F_0) - G_0 Pi_P (O_eps - O_0). Hence C_v(eps) <= 24.373748298 + Delta(eps), Delta = sup ||D_eps u|| / ||O_eps u||.

This script evaluates on a band |k| <= K' (inputs; every cross term inside the band included), from saved full
linearizations in T1's format (t1_maps.py: both parity classes, readings at t = 2 + pi/2, targets at tau = 40):
  C_v      = sup ||F_eps u||_{H^2} / ||O_eps u||_3        (control: T1's 24.3728 at eps = 1e-4, K' = 64)
  C_G0     = sup ||G_0 Pi_P O_eps u|| / ||O_eps u||_3    (must be <= ||G_0|| = 24.3737483)
  Delta    = sup ||D_eps u|| / ||O_eps u||_3
  Delta_F  = sup ||(F_eps - F_0) u|| / ||O_eps u||_3,  Delta_O = sup ||G_0 Pi_P (O_eps - O_0) u|| / ||O_eps u||_3
  gain_s0  = smallest order-zero gain (control: route 3-4 / 6B values)
Norms: T1's order three (OP, OQ in H^4; Rc, Ra in H^3; Lc), speed in H^2, admissible inputs (class-O constraint).

usage: python -B s_delta.py OUT.json maps1.npz [maps2.npz ...]
"""
import json
import math
import sys

import numpy as np
from scipy.special import j0, y0

C = 2.0 + math.pi / 2
R2 = math.sqrt(2.0)


def wvec(coef, sigma):
    L = coef.shape[1]
    k = np.arange(L).astype(float)
    w = (1 + k * k) ** (sigma / 2)
    return np.concatenate([coef[:, :1].real * w[0], R2 * coef[:, 1:L - 1].real * w[1:L - 1],
                           R2 * coef[:, 1:L - 1].imag * w[1:L - 1]], axis=1)


def parse(lab):
    return lab[0], lab[1:4], int(lab[4:])


def null_basis(row):
    nr = np.linalg.norm(row)
    if nr < 1e-9:
        return np.eye(len(row))
    v = (row / nr)[:, None]
    Qm, _ = np.linalg.qr(np.concatenate([v, np.eye(len(row))], axis=1))
    return Qm[:, 1:len(row)]


def u_c(L):
    k = np.arange(L).astype(float)
    kk = np.where(k == 0, 1.0, k)
    u = math.pi * (j0(2 * kk) * y0(kk * C) - y0(2 * kk) * j0(kk * C))
    return np.where(k == 0, 2 * math.log(C / 2), u)


def G0_speed(OP, Rc, Lc):
    """Per-mode least-squares readings-to-speed map at eps = 0, order-three weights; returns speed rfft/n coefficients."""
    L = OP.shape[1]
    k = np.arange(L).astype(float)
    uc = u_c(L)
    w4 = (1 + k * k) ** 2
    w3 = (1 + k * k) ** 1.5
    o1 = w4 * uc
    o2 = 1j * k * w3 * uc
    fh = (np.conj(o1) * w4 * OP + np.conj(o2) * w3 * Rc) / (np.abs(o1) ** 2 + np.abs(o2) ** 2)
    fh[:, 0] = (uc[0] * (OP[:, 0].real + Lc)) / (2 * uc[0] ** 2)
    sym = np.where(k == 0, -2.0, -2 * j0(2 * k))
    return sym * fh


def F0_speed(z, cls, L):
    """Exact eps = 0 speed of each basis input (rfft/n coefficients)."""
    labs = [str(x) for x in z[f"{cls}_labels"]]
    out = np.zeros((len(labs), L), dtype=complex)
    for i, lab in enumerate(labs):
        c, trig, k = parse(lab)
        if c != "P":
            continue
        a = 1.0 if k == 0 else (0.5 if trig == "cos" else -0.5j)
        out[i, k] = (-2.0 if k == 0 else -2 * j0(2 * k)) * a
    return out


def analyze(z, cls, Kp, d="pi2"):
    labs = [str(x) for x in z[f"{cls}_labels"]]
    ks = np.array([parse(l)[2] for l in labs])
    sel = np.nonzero(ks <= Kp)[0]
    N = null_basis(z[f"{cls}_defect"][sel])
    OP, OQ, Rc, Ra, Lc = (z[f"{cls}_{d}_{ch}"] for ch in ("OP", "OQ", "Rc", "Ra", "Lc"))
    A = np.concatenate([wvec(OP, 4), wvec(OQ, 4), wvec(Rc, 3), wvec(Ra, 3), Lc[:, None].real], axis=1).T[:, sel] @ N
    A0 = np.concatenate([wvec(OP, 1), wvec(OQ, 1), wvec(Rc, 0), wvec(Ra, 0), Lc[:, None].real], axis=1).T[:, sel] @ N
    v = z[f"{cls}_end_v"]
    L = v.shape[1]
    Fv = wvec(v, 2).T[:, sel] @ N
    g0 = G0_speed(OP, Rc, Lc.real)
    G = wvec(g0, 2).T[:, sel] @ N
    f0 = F0_speed(z, cls, L)
    F0 = wvec(f0, 2).T[:, sel] @ N
    # G_0 Pi_P O_0: the eps = 0 P-channel readings of each input are exactly its F_0 preimage, so G_0 Pi_P O_0 = F_0
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    good = sv > 1e-13 * sv[0]
    X = Vt[good].T / sv[good]
    sm = lambda B: float(np.linalg.svd(B @ X, compute_uv=False)[0])
    out = {"K'": int(Kp), "n_admissible": int(N.shape[1]), "C_v": sm(Fv), "C_G0": sm(G), "Delta": sm(Fv - G),
           "Delta_F": sm(Fv - F0), "Delta_O": sm(G - F0)}
    # maximizer of Delta and its makeup
    u_, s_, vt_ = np.linalg.svd((Fv - G) @ X, full_matrices=False)
    y = N @ (X @ vt_[0])
    wts = np.where(ks[sel] == 0, 1.0, (1 + ks[sel].astype(float) ** 2) ** 1.5 / R2)
    e = (wts * y) ** 2
    e /= e.sum()
    comp = np.array([parse(labs[i])[0] for i in sel])
    out["Delta_maximizer"] = {"P_fraction_H3": float(e[comp == "P"].sum()), "k_centroid": float((e * ks[sel]).sum()),
                              "dominant": [[labs[sel[i]], float(e[i])] for i in np.argsort(-e)[:4]]}
    # order-zero gain control (L2 input)
    w0 = np.where(ks[sel] == 0, 1.0, 1 / R2)
    Rw = np.linalg.qr(w0[:, None] * N)[1]
    out["gain_s0_min"] = float(np.linalg.svd(A0 @ np.linalg.inv(Rw), compute_uv=False)[-1])
    return out


def main(out, files):
    res = {"doc": __doc__.split("\n\n")[0], "runs": []}
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        K = meta["K"]
        rec = {"file": f, "eps": meta["eps"], "K": K, "n": meta["n"], "table": []}
        for Kp in [x for x in (4, 8, 16, 32, 64, 128) if x <= K]:
            row = {"K'": Kp, "classes": {cls: analyze(z, cls, Kp) for cls in ("E", "O")}}
            for key in ("C_v", "C_G0", "Delta", "Delta_F", "Delta_O"):
                row[key] = max(row["classes"][c][key] for c in ("E", "O"))
            row["gain_s0_min"] = min(row["classes"][c]["gain_s0_min"] for c in ("E", "O"))
            rec["table"].append(row)
            print(json.dumps({"eps": meta["eps"], "K'": Kp, **{k: round(row[k], 7) for k in
                                                                ("C_v", "C_G0", "Delta", "Delta_F", "Delta_O")},
                              "gain_s0": row["gain_s0_min"]}), flush=True)
        res["runs"].append(rec)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
