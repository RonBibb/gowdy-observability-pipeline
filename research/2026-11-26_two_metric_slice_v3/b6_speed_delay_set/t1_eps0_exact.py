"""Exact eps = 0 field map and readings, mode by mode, and comparison with the numerical maps at eps = 0.

At eps = 0 (P = 1/5 - log(t/2)/2, Q = 0) the linearization is diagonal in k:
  f_P mode k (dP_t(2) = f): dP(t) = pi f (J0(2k) Y0(kt) - Y0(2k) J0(kt))  (k >= 1),  dP = 2 f log(t/2)  (k = 0);
    dv = -2 J0(2k) f,  dp = [2 J0(2k)(log k + gamma) - pi Y0(2k)] f  (dp_0 = 0, dv_0 = -2 f),  dlambda_inf = dp;
    readings: dP(c) as above, dlambda_th(c) = dP_th(c), dLambda(c) = mean dP(c); dlambda_th(2) = 0.
  f_Q mode k (dQ_t(2) = e^{-1/5} f): dQ = e^{-1/5} f sin(k(t-2))/k  (free wave, v* = 1/2);
    dq = -e^{-1/5} f sin(2k)/k (dq_0 = -2 e^{-1/5} f), dPi_inf = -2 e^{1/5} cos(2k) f; readings: e^{P(c)} dQ(c) =
    (2/c)^{1/2} f sin(kd)/k ((2/c)^{1/2} f d at k = 0); every other reading vanishes; v, p, lambda_inf unchanged.
Also: exact eps = 0 constants on the complement of the kernel (per-mode ratios, theorem norms, readings D at s = 3),
and the field response on the exact kernel (d = pi/2: even k != 0; d = pi/4: k = 0 mod 4, k != 0).

usage: python -B t1_eps0_exact.py OUT.json [maps_e0.npz]
"""
import json
import math
import sys

import numpy as np
from scipy.special import j0, y0

EG = 0.5772156649015329
E15 = math.exp(0.2)


def br(k, s):
    return (1.0 + k * k) ** (s / 2)


def p_sector(k, c):
    if k == 0:
        dPc = 2 * math.log(c / 2)
        return {"dPc": dPc, "dv": -2.0, "dp": 0.0, "dlam": 0.0}
    dPc = math.pi * (j0(2 * k) * y0(k * c) - y0(2 * k) * j0(k * c))
    dv = -2 * j0(2 * k)
    dp = 2 * j0(2 * k) * (math.log(k) + EG) - math.pi * y0(2 * k)
    return {"dPc": dPc, "dv": dv, "dp": dp, "dlam": dp}


def q_sector(k, c):
    d = c - 2
    if k == 0:
        return {"OQ": math.sqrt(2 / c) * d, "dq": -2 / E15, "dPi": -2 * E15}
    return {"OQ": math.sqrt(2 / c) * math.sin(k * d) / k, "dq": -math.sin(2 * k) / k / E15,
            "dPi": -2 * E15 * math.cos(2 * k)}


def exact_constants(c, Kmax, s=3):
    """Per-mode exact ratios at eps = 0 (cos or sin input of mode k: the H^s norms carry the same factor)."""
    order = {"v": s - 1, "p": s - 1, "q": s, "lam": s - 1, "Pi": s - 2}
    rows = []
    best = {F: (0.0, None) for F in order}
    kernel = []
    for k in range(0, Kmax + 1):
        P = p_sector(k, c)
        Q = q_sector(k, c)
        # reading norms per unit H^s input (common normalization factor cancels between cos/sin; k = 0 separately)
        rP = math.sqrt(br(k, s + 1) ** 2 * P["dPc"] ** 2 + br(k, s) ** 2 * (k * P["dPc"]) ** 2
                       + (P["dPc"] ** 2 if k == 0 else 0.0)) / br(k, s)
        rQ = abs(Q["OQ"]) * br(k, s + 1) / br(k, s)
        fP = {F: abs(P["d" + F]) * br(k, order[F]) / br(k, s) for F in ("v", "p", "lam")}
        fQ = {F: abs(Q["d" + F]) * br(k, order[F]) / br(k, s) for F in ("q", "Pi")}
        row = {"k": k, "reading_P": rP, "reading_Q": rQ, **{f"field_{F}": fP[F] for F in fP},
               **{f"field_{F}": fQ[F] for F in fQ}}
        for F in ("v", "p", "lam"):
            if fP[F] / rP > best[F][0]:
                best[F] = (fP[F] / rP, k)
        if rQ < 1e-12:
            kernel.append({"k": k, "dq_per_unit_H3": fQ["q"], "dPi_per_unit_H3": fQ["Pi"]})
        else:
            for F in ("q", "Pi"):
                if fQ[F] / rQ > best[F][0]:
                    best[F] = (fQ[F] / rQ, k)
        rows.append(row)
    return {"C_complement_of_kernel": {F: {"C": best[F][0], "at_k": best[F][1]} for F in best},
            "kernel_modes": kernel[:12], "kernel_count": len(kernel), "rows": rows[:20]}


def compare(npz):
    z = np.load(npz, allow_pickle=False)
    worst = {}
    for cls in ("E", "O"):
        labs = [str(x) for x in z[f"{cls}_labels"]]
        for i, lab in enumerate(labs):
            comp, trig, k = lab[0], lab[1:4], int(lab[4:])
            def amp(arr):
                ck = arr[i, k]
                if k == 0:
                    return ck.real
                return 2 * ck.real if trig == "cos" else -2 * ck.imag
            if comp == "P":
                ex = p_sector(k, 2 + math.pi / 2)
                ex4 = p_sector(k, 2 + math.pi / 4)
                pairs = [("v", amp(z[f"{cls}_end_v"]), ex["dv"]), ("p", amp(z[f"{cls}_end_p"]), ex["dp"]),
                         ("lam", amp(z[f"{cls}_end_lam"]), ex["dlam"]), ("OP_pi2", amp(z[f"{cls}_pi2_OP"]), ex["dPc"]),
                         ("OP_pi4", amp(z[f"{cls}_pi4_OP"]), ex4["dPc"])]
                cross = [np.max(np.abs(z[f"{cls}_end_{F}"][i])) for F in ("q", "Pi")]
            else:
                ex = q_sector(k, 2 + math.pi / 2)
                ex4 = q_sector(k, 2 + math.pi / 4)
                pairs = [("q", amp(z[f"{cls}_end_q"]), ex["dq"]), ("Pi", amp(z[f"{cls}_end_Pi"]), ex["dPi"]),
                         ("OQ_pi2", amp(z[f"{cls}_pi2_OQ"]), ex["OQ"]), ("OQ_pi4", amp(z[f"{cls}_pi4_OQ"]), ex4["OQ"])]
                cross = [np.max(np.abs(z[f"{cls}_end_{F}"][i])) for F in ("v", "p", "lam")] + \
                        [np.max(np.abs(z[f"{cls}_{d}_{ch}"][i])) for d in ("pi2", "pi4") for ch in ("OP", "Rc", "Ra")]
            for name, num, exv in pairs:
                err = abs(num - exv) / max(abs(exv), 1e-3)
                if err > worst.get(name, (0, None))[0]:
                    worst[name] = (err, lab)
            key = "P_input_cross_max" if comp == "P" else "Q_input_cross_max"
            worst[key] = (max(worst.get(key, (0, None))[0], float(max(cross))), None)
    return {k: {"max_rel_err_or_abs": float(v[0]), "at": v[1]} for k, v in worst.items()}


def coordinator_formula_check():
    """Coordinator: dq_m = -w_m sin(4m)/m for pi-periodic w. Exact: k = 2m, dq_k = -w_k sin(2k)/k (w = dQ_t(2))."""
    rows = []
    for m in (1, 2, 3, 4):
        k = 2 * m
        exact = -math.sin(2 * k) / k
        coord = -math.sin(4 * m) / m
        rows.append({"m": m, "k": k, "exact_dq_over_w": exact, "coordinator": coord, "ratio": coord / exact})
    return rows


if __name__ == "__main__":
    out = {"doc": __doc__.split("\n\n")[0]}
    for name, d in (("pi4", math.pi / 4), ("pi2", math.pi / 2)):
        out[f"exact_constants_{name}"] = exact_constants(2 + d, 400)
    out["coordinator_formula"] = coordinator_formula_check()
    if len(sys.argv) > 2:
        out["numerical_vs_exact_eps0"] = compare(sys.argv[2])
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps({k: out[k] for k in out if k.startswith("exact_constants")}, default=str)[:3000])
    print(json.dumps(out.get("numerical_vs_exact_eps0"), indent=1))
