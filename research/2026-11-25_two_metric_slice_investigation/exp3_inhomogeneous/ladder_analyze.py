"""Assemble the truncated observation matrices and track the smallest gains and their directions.

Usage: python -B ladder_analyze.py <tag> [s] > ladder_<tag>_s<s>.json
"""
import glob
import json
import math
import os
import platform
import sys

import numpy as np

from linearized_observation import CHANNEL_SETS

SCRATCH = "/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous"
K0 = 4
LOW = 16


def load_class(tag, r, s):
    files = sorted(glob.glob(os.path.join(SCRATCH, tag, f"class{r}_band*_chunk*.npz")))
    chunks = [np.load(f) for f in files]
    k_union = np.unique(np.concatenate([c["k_out"] for c in chunks]))
    pos = {int(k): i for i, k in enumerate(k_union)}
    inputs, data = [], {ch: [] for ch in ("OP", "OQ", "Rc", "Ra")}
    lam = []
    for c in chunks:
        rows = np.array([pos[int(k)] for k in c["k_out"]])
        for j, (comp, k) in enumerate(zip(c["comp_in"], c["k_in"])):
            inputs.append((str(comp), int(k)))
            for ch in data:
                col = np.zeros(len(k_union), dtype=complex)
                col[rows] = c[f"s{s}_{ch}"][j]
                data[ch].append(col)
            lam.append(c[f"s{s}_Lam"][j])
    cols = {ch: np.array(v) for ch, v in data.items()}
    cols["Lam"] = np.array(lam)
    return inputs, cols, k_union


def admissible_basis(inputs, r):
    """Matrix E (n_inputs x n_adm): admissible combinations; labels for each admissible column."""
    n = len(inputs)
    labels, columns = [], []
    idx = {lab: i for i, lab in enumerate(inputs)}
    for i, lab in enumerate(inputs):
        if r == 0 and lab in (("Q", K0), ("Q", -K0)):
            continue
        e = np.zeros(n)
        e[i] = 1.0
        columns.append(e)
        labels.append(lab)
    if r == 0 and ("Q", K0) in idx and ("Q", -K0) in idx:
        e = np.zeros(n)
        e[idx[("Q", K0)]] = 1 / math.sqrt(2)
        e[idx[("Q", -K0)]] = -1 / math.sqrt(2)
        columns.append(e)
        labels.append(("Q", "sin4"))
    return np.array(columns).T, labels


def matrix_for(cols, channel_set, select):
    blocks = []
    for name in CHANNEL_SETS[channel_set]:
        block = cols[name][select]
        if block.ndim == 1:
            block = block[:, None]
        blocks.append(block)
    return np.concatenate(blocks, axis=1).T


def mode_of(label):
    return K0 if label[1] == "sin4" else abs(int(label[1]))


def describe(v, labels, N):
    w = np.abs(v) ** 2
    w = w / w.sum()
    modes = np.array([mode_of(l) for l in labels])
    comps = np.array([l[0] for l in labels])
    order = np.argsort(-w)[:6]
    return {"low_mass_k<=16": float(w[modes <= LOW].sum()),
            "cutoff_mass_k>N/2": float(w[modes > N / 2].sum()),
            "centroid_|k|": float((w * modes).sum()),
            "P_mass": float(w[comps == "P"].sum()),
            "dominant": [[str(labels[i][0]), str(labels[i][1]), float(w[i])] for i in order]}


def analyze(tag, s, ladder):
    per_class = {}
    for r in range(K0 // 2 + 1):
        inputs, cols, k_union = load_class(tag, r, s)
        E, labels = admissible_basis(inputs, r)
        adm = {ch: (E.T @ val) if val.ndim == 2 else E.T @ val for ch, val in cols.items()}
        per_class[r] = (labels, adm)
    out = {}
    for channel_set in CHANNEL_SETS:
        rows = []
        previous = {}
        for N in ladder:
            entries = []
            smax = 0.0
            for r, (labels, adm) in per_class.items():
                sel = np.array([mode_of(l) <= N for l in labels])
                if not sel.any():
                    continue
                A = matrix_for(adm, channel_set, sel)
                U, S, Vh = np.linalg.svd(A, full_matrices=False)
                smax = max(smax, float(S[0]))
                sub_labels = [l for l, keep in zip(labels, sel) if keep]
                for i in range(1, min(6, len(S)) + 1):
                    v = Vh[-i].conj()
                    entries.append({"class": r, "sigma": float(S[-i]), "vector": v, "labels": sub_labels})
            entries.sort(key=lambda e: e["sigma"])
            best = entries[0]
            desc = describe(best["vector"], best["labels"], N)
            overlap = None
            if previous and previous["class"] == best["class"]:
                prev_map = {l: x for l, x in zip(previous["labels"], previous["vector"])}
                vp = np.array([prev_map.get(l, 0.0) for l in best["labels"]])
                overlap = float(abs(np.vdot(vp, best["vector"])) /
                                (np.linalg.norm(vp) * np.linalg.norm(best["vector"]) + 1e-300))
            low_type = [e for e in entries if describe(e["vector"], e["labels"], N)["low_mass_k<=16"] >= 0.9]
            rows.append({
                "N": N, "sigma_max": smax, "sigma_min": best["sigma"],
                "sigma_min_over_sigma_max": best["sigma"] / smax, "minimizer_class": best["class"],
                "minimizer": desc, "overlap_with_previous_N_minimizer": overlap,
                "six_smallest_across_classes": [
                    {"class": e["class"], "sigma": e["sigma"],
                     "dominant_mode": describe(e["vector"], e["labels"], N)["dominant"][0],
                     "low_mass": describe(e["vector"], e["labels"], N)["low_mass_k<=16"]}
                    for e in entries[:6]],
                "smallest_low_mode_type_sigma": (min(e["sigma"] for e in low_type) if low_type else None),
            })
            previous = best
        out[channel_set] = rows
    return out


if __name__ == "__main__":
    tag = sys.argv[1]
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ladder = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else
                               "8,16,32,64,128,256,512,1024,2048".split(","))]
    res = analyze(tag, s, ladder)
    print(json.dumps({"platform": platform.platform(), "tag": tag, "sobolev_s": s, "ladder": ladder,
                      "results": res}, indent=1))
