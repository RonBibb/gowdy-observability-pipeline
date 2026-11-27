"""Route T1 analysis: best constants C_F(eps, d) = sup ||dF|| / ||d readings|| over admissible velocities, from saved maps.

Norms (s = 3 unless stated): readings D = (dP(c), e^{P(c)} dQ(c)) in H^{s+1}, dlambda_th(c), dlambda_th(2) in H^s,
|dLambda(c)|, Euclidean sum of squares; A = (dP(c), e^{P(c)} dQ(c), dlambda_th(c)). Targets in the theorem norms:
v, p in H^{s-1}, q in H^s, lambda_inf in H^{s-1}, Pi_inf in H^{s-2}; variants raise every target order by 1 or 2.
C_vel = sup ||f||_{H^s} / ||d readings||. ||DF|| = sup ||dF|| / ||f||_{H^s}. Inputs truncated to |k| <= K' (columns are
independent integrations, so every K' <= K is read from one run). Parity classes decouple; constants = max over classes.

usage: python -B t1_analyze.py OUT.json maps1.npz [maps2.npz ...]
"""
import json
import math
import sys

import numpy as np

FIELDS = ("v", "p", "q", "lam", "Pi")
VARIANTS = {"theorem": {"v": 2, "p": 2, "q": 3, "lam": 2, "Pi": 1},
            "plus1": {"v": 3, "p": 3, "q": 4, "lam": 3, "Pi": 2},
            "plus2": {"v": 4, "p": 4, "q": 5, "lam": 4, "Pi": 3}}


def wvec(coef, sigma):
    """(m, L) rfft/n coefficients -> (m, 2L-3) real vectors whose Euclidean norm is the H^sigma norm (Nyquist dropped)."""
    L = coef.shape[1]
    k = np.arange(L).astype(float)
    w = (1 + k * k) ** (sigma / 2)
    return np.concatenate([coef[:, :1].real * w[0], math.sqrt(2) * coef[:, 1:L - 1].real * w[1:L - 1],
                           math.sqrt(2) * coef[:, 1:L - 1].imag * w[1:L - 1]], axis=1)


def reading_matrix(z, cls, d, cfg, s):
    blocks = [wvec(z[f"{cls}_{d}_OP"], s + 1), wvec(z[f"{cls}_{d}_OQ"], s + 1), wvec(z[f"{cls}_{d}_Rc"], s)]
    if cfg == "D":
        blocks += [wvec(z[f"{cls}_{d}_Ra"], s), z[f"{cls}_{d}_Lc"][:, None]]
    return np.concatenate(blocks, axis=1).T


def parse(lab):
    return lab[0], lab[1:4], int(lab[4:])


def null_basis(row):
    # Class E has an identically zero defect (mean of an odd function); only roundoff remains there, and treating it as a
    # constraint would remove a random direction. Class O's defect is ~ 4 eps; eps = 0 makes it vacuous too.
    nr = np.linalg.norm(row)
    if nr < 1e-9:
        return np.eye(len(row))
    v = (row / nr)[:, None]
    Qm, _ = np.linalg.qr(np.concatenate([v, np.eye(len(row))], axis=1))
    return Qm[:, 1:len(row)]


def describe(y, labs, wts):
    e = (wts * y) ** 2
    e = e / e.sum()
    ks = np.array([parse(l)[2] for l in labs])
    comp = np.array([parse(l)[0] for l in labs])
    order = np.argsort(-e)[:4]
    return {"P_fraction_H3": float(e[comp == "P"].sum()), "k_centroid": float((e * ks).sum()),
            "dominant": [[str(labs[i]), float(e[i])] for i in order]}


def constants(z, cls, d, cfg, s, Kp, tag="end"):
    labs = [str(x) for x in z[f"{cls}_labels"]]
    ks = np.array([parse(l)[2] for l in labs])
    sel = np.nonzero(ks <= Kp)[0]
    labs = [labs[i] for i in sel]
    ks = ks[sel]
    wts = np.where(ks == 0, 1.0, (1 + ks.astype(float) ** 2) ** (s / 2) / math.sqrt(2))
    N = null_basis(z[f"{cls}_defect"][sel])
    A = reading_matrix(z, cls, d, cfg, s)[:, sel] @ N
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    kern = sv < 1e-13 * sv[0]
    out = {"n_inputs": int(len(sel)), "n_admissible": int(N.shape[1]), "kernel_dim_1e-13": int(kern.sum()),
           "gain_min_over_inputH3": None}
    WN = wts[:, None] * N
    Qw, Rw = np.linalg.qr(WN)
    Rinv = np.linalg.inv(Rw)
    # smallest gain in the H^s input norm: sigma_min(A Rinv)
    g = np.linalg.svd(A @ Rinv, compute_uv=False)
    out["gain_min_over_inputH3"] = float(g[-1])
    out["C_vel"] = float(1 / g[-1]) if g[-1] > 0 else math.inf
    # velocity constants in weaker input norms H^sig (readings unchanged): sup ||f||_{H^sig} / ||dO||
    out["C_vel_by_input_order"] = {}
    for sig in (0, 1, 2, 3):
        wsig = np.where(ks == 0, 1.0, (1 + ks.astype(float) ** 2) ** (sig / 2) / math.sqrt(2))
        Rs = np.linalg.qr(wsig[:, None] * N)[1]
        gsig = np.linalg.svd(A @ np.linalg.inv(Rs), compute_uv=False)[-1]
        out["C_vel_by_input_order"][str(sig)] = float(1 / gsig) if gsig > 0 else math.inf
    good = ~kern
    X = N @ Vt[good].T / sv[good]
    # weakest reading direction (C_vel maximizer): unit H^s input yw with reading norm g_min
    _, gs, gVt = np.linalg.svd(A @ Rinv)
    yw = N @ (Rinv @ gVt[-1])
    gmin = float(gs[-1])
    out["weakest_direction"] = describe(yw, labs, wts)
    out["fields"] = {}
    for var, orders in VARIANTS.items():
        out["fields"][var] = {}
        for F in FIELDS:
            M = wvec(z[f"{cls}_{tag}_{F}"], orders[F]).T[:, sel]
            B = M @ X
            u, cs, vt = np.linalg.svd(B, full_matrices=False)
            C = float(cs[0])
            ystar = X @ vt[0]
            opn = float(np.linalg.svd(M @ N @ Rinv, compute_uv=False)[0])
            ent = {"C_F": C, "DF_op": opn, "composition_bound": opn * out["C_vel"],
                   "easier_factor": opn * out["C_vel"] / C if C > 0 else math.inf,
                   "field_on_weakest_direction_per_unit_H3": float(np.linalg.norm(M @ yw)),
                   "ratio_on_weakest_direction": float(np.linalg.norm(M @ yw) / gmin) if gmin > 0 else math.inf}
            if kern.any():
                Kb = N @ Vt[kern].T
                ent["field_on_kernel_max"] = float(np.linalg.svd(M @ Kb @ np.linalg.inv(
                    np.linalg.qr(wts[:, None] * Kb)[1]), compute_uv=False)[0])
            if var == "theorem":
                ent["maximizer"] = describe(ystar, labs, wts)
            out["fields"][var][F] = ent
    return out


def main(out, files):
    res = {"doc": __doc__.split("\n\n")[0], "runs": []}
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        K = meta["K"]
        rec = {"file": f, "eps": meta["eps"], "K": K, "n": meta["n"], "meta": meta, "table": []}
        ladder = [x for x in (4, 8, 16, 32, 64, 128) if x <= K]
        for d in ("pi4", "pi2"):
            for cfg in ("D", "A"):
                for Kp in (ladder if cfg == "D" else [ladder[-1]]):
                    row = {"d": d, "cfg": cfg, "Kp": Kp, "s": 3, "classes": {}}
                    for cls in ("E", "O"):
                        row["classes"][cls] = constants(z, cls, d, cfg, 3, Kp)
                    # max over classes
                    cl = row["classes"]
                    row["C_vel"] = max(cl[c]["C_vel"] for c in cl)
                    row["C"] = {var: {F: max(cl[c]["fields"][var][F]["C_F"] for c in cl) for F in FIELDS}
                                for var in VARIANTS}
                    row["DF_op"] = {F: max(cl[c]["fields"]["theorem"][F]["DF_op"] for c in cl) for F in FIELDS}
                    row["C_vel_by_input_order"] = {sg: max(cl[c]["C_vel_by_input_order"][sg] for c in cl)
                                                   for sg in ("0", "1", "2", "3")}
                    rec["table"].append(row)
                    print(json.dumps({"eps": meta["eps"], "d": d, "cfg": cfg, "Kp": Kp, "C_vel": row["C_vel"],
                                      "C_vel_H2": row["C_vel_by_input_order"]["2"],
                                      "C_theorem": {F: round(x, 4) for F, x in row["C"]["theorem"].items()}}),
                          flush=True)
            # s = 0 control (route 3-4 wave-4 norms): smallest D gain in the L2 input norm, full K
            ctl = {}
            for cls in ("E", "O"):
                labs = [str(x) for x in z[f"{cls}_labels"]]
                ks = np.array([parse(l)[2] for l in labs])
                wts = np.where(ks == 0, 1.0, 1 / math.sqrt(2))
                N = null_basis(z[f"{cls}_defect"])
                A = reading_matrix(z, cls, d, "D", 0) @ N
                Qw, Rw = np.linalg.qr(wts[:, None] * N)
                ctl[cls] = float(np.linalg.svd(A @ np.linalg.inv(Rw), compute_uv=False)[-1])
            rec[f"s0_D_gain_{d}"] = {"by_class": ctl, "min": min(ctl.values())}
        # convergence of the tail limits: tau_end - 10 vs tau_end
        conv = {}
        for cls in ("E", "O"):
            for F in FIELDS:
                a, b = z[f"{cls}_mid_{F}"], z[f"{cls}_end_{F}"]
                conv[f"{cls}_{F}"] = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        rec["tail_limit_change_rel"] = conv
        res["runs"].append(rec)
        json.dump(res, open(out, "w"), indent=1, default=float)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
