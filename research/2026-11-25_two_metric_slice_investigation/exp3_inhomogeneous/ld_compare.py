"""Compare binary128 GBS columns (two macro steps) with float64 DOP853 columns; mpmath SVD.

Usage: python -B ld_compare.py <f64 tag> <ldM1.json> <ldM2.json> [...more classes as pairs] > out.json
Pairs are given as  r:fileA:fileB  (class r, two macro-step counts of the same problem).
"""
import glob
import json
import math
import os
import platform
import sys
import time

import mpmath as mp
import numpy as np

from ld_integrator import householder_r, mp_singular_values
from ladder_analyze import admissible_basis, matrix_for, SCRATCH

LD, CLD = np.longdouble, np.clongdouble


def decode(entry):
    vals = np.array([LD(re) + 1j * LD(im) for re, im in entry["data"]], dtype=CLD)
    return vals.reshape(entry["shape"])


def load_ld(path):
    d = json.load(open(path))
    cols = {k: decode(v) for k, v in d["columns"].items()}
    labels = [(str(c), int(k)) for c, k in d["labels"]]
    return d, labels, cols


def load_f64(tag, r, labels, k_out):
    files = sorted(glob.glob(os.path.join(SCRATCH, tag, f"class{r}_band0_chunk*.npz")))
    z = np.load(files[0])
    assert list(z["k_out"]) == list(k_out), "grid mismatch"
    lab64 = [(str(c), int(k)) for c, k in zip(z["comp_in"], z["k_in"])]
    order = [lab64.index(l) for l in labels]
    return {ch: (z[f"s0_{ch}"][order] if z[f"s0_{ch}"].ndim == 2 else z[f"s0_{ch}"][order])
            for ch in ("OP", "OQ", "Rc", "Ra", "Lam")}


def svd_f64(cols, labels, r, channel_set):
    E, adm_labels = admissible_basis(labels, r)
    adm = {ch: E.T @ v for ch, v in cols.items()}
    A = matrix_for(adm, channel_set, np.ones(len(adm_labels), dtype=bool))
    return np.linalg.svd(A.astype(np.complex128), compute_uv=False), A


def svd_ld(cols, labels, r, channel_set):
    E, adm_labels = admissible_basis(labels, r)
    E = E.astype(LD)
    adm = {ch: (E.T @ v) for ch, v in cols.items()}
    A = matrix_for(adm, channel_set, np.ones(len(adm_labels), dtype=bool))
    R = householder_r(A)
    return mp_singular_values(R, dps=40), A


if __name__ == "__main__":
    tag = sys.argv[1]
    t0 = time.time()
    out = {"platform": platform.platform(), "f64_tag": tag, "classes": []}
    for spec in sys.argv[2:]:
        r, fa, fb = spec.split(":")
        r = int(r)
        da, labels, ca = load_ld(fa)
        db, labels_b, cb = load_ld(fb)
        assert labels == labels_b
        c64 = load_f64(tag, r, labels, da["k_out"])
        entry = {"class": r, "kmax": da["kmax"], "M": [da["M"], db["M"]], "L": [da["L"], db["L"]],
                 "grid": da["grid"], "max_extrapolation_increment": [da["max_extrapolation_increment"],
                                                                       db["max_extrapolation_increment"]]}
        diffs_ld, diffs_64 = {}, {}
        for ch in ca:
            diffs_ld[ch] = float(np.max(np.abs(ca[ch] - cb[ch]))) if ca[ch].size else 0.0
            diffs_64[ch] = float(np.max(np.abs(ca[ch].astype(np.complex128) - c64[ch]))) if ca[ch].size else 0.0
        entry["max_entry_difference_two_macro_steps_binary128"] = diffs_ld
        entry["max_entry_difference_binary128_vs_float64_dop853"] = diffs_64
        sets = {}
        for cs in ("two_full_metrics", "terminal_metric_initial_orbit", "orbit_only"):
            s64, _ = svd_f64(c64, labels, r, cs)
            sld, _ = svd_ld(cb, labels, r, cs)
            sld_a, _ = svd_ld(ca, labels, r, cs)
            with mp.workdps(40):
                sets[cs] = {
                    "float64_dop853_lapack_smallest3": [float(x) for x in s64[-3:][::-1]],
                    "binary128_gbs_mpmath_smallest3": [mp.nstr(x, 25) for x in sld[:3]],
                    "binary128_two_macro_steps_sigma_min_difference": mp.nstr(abs(sld[0] - sld_a[0]), 5),
                    "relative_difference_sigma_min_f64_vs_binary128": float(abs(mp.mpf(s64[-1]) - sld[0]) / sld[0]),
                    "sigma_max_binary128": mp.nstr(sld[-1], 20),
                }
        entry["singular_values"] = sets
        out["classes"].append(entry)
    out["wall_seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
