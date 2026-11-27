"""Route 3.1: smallest gains of the linearized Ernst-node observation map for five measurement configurations.

Reads the v1 Experiment 3 Bloch columns (exact coordinate linearization, DOP853 rtol 1e-12, unit H^s velocity inputs,
channel weights of v1 linearized_observation.py) from v1 scratch, and recombines the channels into the v2 configurations:

  O = (OP, OQ)                 terminal orbit fields, weight sqrt(c/a)<k>^{s+1}
  A = O + Rc                   + terminal metric gradient dlambda_theta(c), weight sqrt(c/a)/(2c)<k>^s
  B = O + Lam                  + terminal absolute mean dLambda(c) (common anchor at a), weight sqrt(c/a)/(2c)
  C = O + Rc + Lam             both terminal readings (v1 "terminal_metric_initial_orbit")
  D = O + Rc + Lam + Ra        both full metric profiles (v1 "two_full_metrics")

Method: per Bloch class r and channel, the admissible Gram block G_ch = E^T A_ch^H A_ch E over every admissible input up to
Nmax (E = v1's admissible basis: the class-0 pair (Q, +-k0) enters only as the sin(k0 th) combination). A configuration's
Gram is the sum of its channel blocks, and the truncation at N is the leading principal sub-block over inputs |k| <= N, so
one Gram per channel serves every N. Smallest gains are square roots of the smallest eigenvalues (numpy eigh). A direct
SVD of the stacked rows checks the Gram route at one N per configuration.

usage: python -B config_ladder.py <v1_tag> <s> <Nmax> <out.json>
"""
import glob
import hashlib
import json
import math
import os
import platform
import sys
import time

import numpy as np

V1_SCRATCH = "/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous"
K0 = 4
CHANNELS = ("OP", "OQ", "Rc", "Lam", "Ra")
CONFIGS = {"O": ("OP", "OQ"), "A": ("OP", "OQ", "Rc"), "B": ("OP", "OQ", "Lam"),
           "C": ("OP", "OQ", "Rc", "Lam"), "D": ("OP", "OQ", "Rc", "Lam", "Ra")}
WEIGHTS = {"OP": "sqrt(c/a) <k>^(s+1) * coeff of dP(c)", "OQ": "sqrt(c/a) <k>^(s+1) * coeff of e^{P(c)} dQ(c)",
           "Rc": "sqrt(c/a)/(2c) <k>^s * coeff of dlambda_theta(c)",
           "Lam": "sqrt(c/a)/(2c) * (d mean lambda(c)), anchor d mean lambda(a) = 0",
           "Ra": "<k>^s * coeff of dlambda_theta(a)/(2a) = -<f, U_theta(a)>"}


def load_class(tag, r, s, Nmax):
    files = sorted(glob.glob(os.path.join(V1_SCRATCH, tag, f"class{r}_band*_chunk*.npz")))
    chunks = [np.load(f) for f in files]
    k_union = np.unique(np.concatenate([c["k_out"] for c in chunks]))
    pos = {int(k): i for i, k in enumerate(k_union)}
    inputs, cols = [], {ch: [] for ch in CHANNELS}
    sha = hashlib.sha256()
    for f, c in zip(files, chunks):
        sha.update(open(f, "rb").read())
        rows = np.array([pos[int(k)] for k in c["k_out"]])
        for j, (comp, k) in enumerate(zip(c["comp_in"], c["k_in"])):
            if abs(int(k)) > Nmax:
                continue
            inputs.append((str(comp), int(k)))
            for ch in ("OP", "OQ", "Rc", "Ra"):
                col = np.zeros(len(k_union), dtype=complex)
                col[rows] = c[f"s{s}_{ch}"][j]
                cols[ch].append(col)
            cols["Lam"].append(np.array([c[f"s{s}_Lam"][j]]))
    mats = {ch: np.array(v).T for ch, v in cols.items()}   # rows = outputs, columns = inputs
    return inputs, mats, k_union, sha.hexdigest(), files


def admissible_basis(inputs, r):
    idx = {lab: i for i, lab in enumerate(inputs)}
    labels, columns = [], []
    for i, lab in enumerate(inputs):
        if r == 0 and lab in (("Q", K0), ("Q", -K0)):
            continue
        e = np.zeros(len(inputs))
        e[i] = 1.0
        columns.append(e)
        labels.append(lab)
    if r == 0:
        e = np.zeros(len(inputs))
        e[idx[("Q", K0)]] = 1 / math.sqrt(2)
        e[idx[("Q", -K0)]] = -1 / math.sqrt(2)
        columns.append(e)
        labels.append(("Q", "sin4"))
    return np.array(columns).T, labels


def mode_of(label):
    return K0 if label[1] == "sin4" else abs(int(label[1]))


def describe(v, labels, N):
    w = np.abs(v) ** 2
    w = w / w.sum()
    modes = np.array([mode_of(l) for l in labels])
    comps = np.array([l[0] for l in labels])
    order = np.argsort(-w)[:4]
    return {"low_mass_k<=16": float(w[modes <= 16].sum()), "cutoff_mass_k>N/2": float(w[modes > N / 2].sum()),
            "centroid_|k|": float((w * modes).sum()), "P_mass": float(w[comps == "P"].sum()),
            "dominant": [[str(labels[i][0]), str(labels[i][1]), float(w[i])] for i in order]}


def block_hash(M):
    return hashlib.sha256(np.ascontiguousarray(M).tobytes()).hexdigest()[:16]


def main(tag, s, Nmax, out):
    t0 = time.time()
    ladder = [N for N in (8, 16, 32, 64, 128, 256, 512, 1024, 2048) if N <= Nmax]
    per_class = {}
    rows_record = {}
    for r in range(K0 // 2 + 1):
        inputs, mats, k_union, sha, files = load_class(tag, r, s, Nmax)
        E, labels = admissible_basis(inputs, r)
        adm = {ch: M @ E for ch, M in mats.items()}
        grams = {ch: A.conj().T @ A for ch, A in adm.items()}
        modes = np.array([mode_of(l) for l in labels])
        order = np.argsort(modes, kind="stable")
        labels = [labels[i] for i in order]
        modes = modes[order]
        grams = {ch: G[np.ix_(order, order)] for ch, G in grams.items()}
        adm = {ch: A[:, order] for ch, A in adm.items()}
        zero_row = np.nonzero(k_union == 0)[0]
        rows_record[r] = {
            "input_files_sha256": sha, "n_files": len(files), "n_admissible_inputs": len(labels),
            "output_modes": {"count": int(len(k_union)), "min": int(k_union.min()), "max": int(k_union.max())},
            "channels": {ch: {"rows": int(adm[ch].shape[0]), "max_abs_entry": float(np.max(np.abs(adm[ch]))),
                              "block_sha256_16": block_hash(adm[ch]), "weight": WEIGHTS[ch]} for ch in CHANNELS},
            "Rc_zero_frequency_row_max_abs_on_admissible_space": (
                float(np.max(np.abs(adm["Rc"][zero_row[0]]))) if len(zero_row) else None),
            "Rc_zero_frequency_row_max_abs_raw_inputs": (
                float(np.max(np.abs(mats["Rc"][zero_row[0]]))) if len(zero_row) else None),
            "Lam_row_by_input_mode": ({str(int(m)): float(np.max(np.abs(adm["Lam"][0, modes == m])))
                                       for m in sorted(set(modes.tolist()))[:6]} if r == 0 else "identically zero"),
        }
        per_class[r] = (labels, modes, grams, adm)
        print(json.dumps({"class": r, "inputs": len(labels), "elapsed_s": time.time() - t0}), file=sys.stderr,
              flush=True)
    results = {}
    for name, chans in CONFIGS.items():
        rows = []
        for N in ladder:
            entries, smax = [], 0.0
            per_class_min = {}
            for r, (labels, modes, grams, adm) in per_class.items():
                sel = modes <= N
                n_sel = int(sel.sum())
                if n_sel == 0:
                    continue
                G = sum(grams[ch][:n_sel, :n_sel] for ch in chans)
                w, V = np.linalg.eigh(G)
                gains = np.sqrt(np.maximum(w, 0.0))
                smax = max(smax, float(gains[-1]))
                per_class_min[str(r)] = [float(x) for x in gains[:3]]
                for i in range(min(3, len(gains))):
                    entries.append((float(gains[i]), r, V[:, i], labels[:n_sel]))
            entries.sort(key=lambda e: e[0])
            g0, r0, v0, lab0 = entries[0]
            rows.append({"N": N, "sigma_min": g0, "sigma_max": smax, "minimizer_class": r0,
                         "minimizer": describe(v0, lab0, N), "per_class_three_smallest": per_class_min,
                         "six_smallest": [[e[0], e[1]] for e in entries[:6]]})
        results[name] = rows
        print(json.dumps({"config": name, "elapsed_s": time.time() - t0}), file=sys.stderr, flush=True)
    # Gram route against a direct SVD of the stacked rows, one N per configuration (largest N <= 256).
    Ncheck = max(N for N in ladder if N <= 256)
    checks = {}
    for name, chans in CONFIGS.items():
        best = []
        for r, (labels, modes, grams, adm) in per_class.items():
            n_sel = int((modes <= Ncheck).sum())
            A = np.concatenate([adm[ch][:, :n_sel] for ch in chans], axis=0)
            best.append(float(np.linalg.svd(A, compute_uv=False)[-1]))
        svd_min = min(best)
        gram_min = [row for row in results[name] if row["N"] == Ncheck][0]["sigma_min"]
        checks[name] = {"N": Ncheck, "svd_sigma_min": svd_min, "gram_sigma_min": gram_min,
                        "relative_difference": abs(svd_min - gram_min) / svd_min}
    rows_passed = {name: {"channels_in_order": list(chans),
                          "per_class_rows": {str(r): {ch: rows_record[r]["channels"][ch]["rows"] for ch in chans}
                                             for r in rows_record}} for name, chans in CONFIGS.items()}
    print(json.dumps({"platform": platform.platform(), "v1_tag": tag, "v1_scratch": V1_SCRATCH, "sobolev_s": s,
                      "Nmax": Nmax, "ladder": ladder, "configs": {k: list(v) for k, v in CONFIGS.items()},
                      "rows_passed": rows_passed, "rows_record_by_class": rows_record,
                      "gram_vs_svd_check": checks, "results": results, "wall_seconds": time.time() - t0}, indent=1),
          file=open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
