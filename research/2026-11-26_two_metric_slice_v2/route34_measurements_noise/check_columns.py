"""Route 3.1 independence check: v1 Bloch columns against a direct full-grid tangent-linear computation (v2 code).

The v2 computation uses the exact Ernst background on a uniform grid of the whole circle (no Bloch reduction), its own
right-hand side and a fixed-step GBS integrator; v1 used a Bloch carrier form and DOP853 (rtol 1e-12).
Compared: all five channels (OP, OQ, Rc, Ra, Lam) with v1's s = 0 weights, for class-0 and class-1 inputs |k| <= 16.

usage: python -B check_columns.py <v1_tag> <quotient> <n_full> OUT_JSON
"""
import json
import math
import sys
import time

import numpy as np

import v2core

V1_SCRATCH = "/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp3_inhomogeneous"


def main(tag, quotient, n_full, out):
    t0 = time.time()
    bg = v2core.ErnstV2()
    d = v2core.golden_delay(quotient)
    a, c = bg.a, bg.a + d
    rec = {"tag": tag, "delay": d, "n_full": n_full, "classes": {}}
    for r in (0, 1):
        z = np.load(f"{V1_SCRATCH}/{tag}/class{r}_band0_chunk0.npz")
        pick = [j for j, k in enumerate(z["k_in"]) if abs(int(k)) <= 16]
        inputs = [(str(z["comp_in"][j]), int(z["k_in"][j])) for j in pick]
        res = v2core.linearized_columns(bg, c, n_full, inputs)
        kfull = res["k"]
        pos = {int(k): i for i, k in enumerate(kfull)}
        kout = z["k_out"]
        inside = np.array([abs(int(k)) < n_full // 2 for k in kout])
        idx = np.array([pos[int(k)] for k in kout[inside]])
        kw = np.sqrt(1.0 + kout[inside].astype(float) ** 2)
        sc = math.sqrt(c / a)
        mine = {"OP": sc * kw * res["OP"][:, idx], "OQ": sc * kw * res["OQ"][:, idx],
                "Rc": sc / (2 * c) * res["Rc_raw"][:, idx], "Ra": res["Ra_raw"][:, idx] / (2 * a),
                "Lam": sc / (2 * c) * res["Lam_raw"]}
        theirs = {ch: z[f"s0_{ch}"][pick][:, inside] for ch in ("OP", "OQ", "Rc", "Ra")}
        theirs["Lam"] = z["s0_Lam"][pick]
        diffs = {ch: float(np.max(np.abs(mine[ch] - theirs[ch]))) for ch in mine}
        scale = {ch: float(np.max(np.abs(theirs[ch]))) for ch in mine}
        outside = float(np.max(np.abs(np.concatenate([z[f"s0_{ch}"][pick][:, ~inside] for ch in ("OP", "OQ", "Rc")],
                                                     axis=1)))) if (~inside).any() else 0.0
        rec["classes"][str(r)] = {"inputs": inputs, "max_abs_difference": diffs, "max_abs_entry": scale,
                                  "v1_entries_beyond_full_grid_max_abs": outside, "gbs_calls": res["calls"],
                                  "H": res["H"]}
        print(json.dumps({"class": r, "diffs": diffs, "elapsed_s": time.time() - t0}), flush=True)
    # GBS self-refinement on class 1: halve the macro step.
    z = np.load(f"{V1_SCRATCH}/{tag}/class1_band0_chunk0.npz")
    inputs = [(str(z["comp_in"][j]), int(z["k_in"][j])) for j, k in enumerate(z["k_in"]) if abs(int(k)) <= 16][:6]
    r1 = v2core.linearized_columns(bg, c, n_full, inputs)
    r2 = v2core.linearized_columns(bg, c, n_full, inputs, H=r1["H"] / 2)
    rec["gbs_half_step_max_abs_change"] = {ch: float(np.max(np.abs(r1[ch] - r2[ch])))
                                           for ch in ("OP", "OQ", "Rc_raw", "Ra_raw", "Lam_raw")}
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
