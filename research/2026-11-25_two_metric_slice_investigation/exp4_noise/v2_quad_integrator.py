"""Independent check of selected modal transfers: classical RK4 in binary128 (np.longdouble, ~33 digits)
with step halving and Richardson extrapolation, compared with the float64 DOP853 transfers of E1.

usage: python -B v2_quad_integrator.py TRANSFER_DIR OUT_JSON
"""
import json
import math
import os
import sys
import time

import numpy as np

from gowdy_core import CircularLoop, energy_matrices, modal_rows, smallest_singular

LD = np.longdouble
CLD = np.clongdouble


def rk4_transfers(a, c, R0, Rt0, k0, ks, steps):
    ks = np.asarray(ks, dtype=LD)
    n = len(ks)
    Jm = np.array([[0, -1], [1, 0]], dtype=LD)
    k0 = LD(k0)

    def f(t, R, v, z, zt):
        om = k0 * np.cosh(R)
        pot = np.array([(k0 * np.sinh(R)) ** 2, -v * v], dtype=LD)
        ztt = (-zt / t - (ks * ks + om * om)[:, None, None] * z
               + CLD(2j) * om * ks[:, None, None] * np.einsum("ij,njk->nik", Jm, z)
               - pot[None, :, None] * z)
        return v, -v / t - k0 * k0 * np.sinh(R) * np.cosh(R), zt, ztt

    t = LD(a)
    h = (LD(c) - LD(a)) / LD(steps)
    R, v = LD(R0), LD(Rt0)
    z = np.zeros((n, 2, 2), dtype=CLD)
    zt = np.tile(np.eye(2, dtype=CLD), (n, 1, 1))
    for _ in range(steps):
        k1 = f(t, R, v, z, zt)
        k2 = f(t + h / 2, R + h / 2 * k1[0], v + h / 2 * k1[1], z + h / 2 * k1[2], zt + h / 2 * k1[3])
        k3 = f(t + h / 2, R + h / 2 * k2[0], v + h / 2 * k2[1], z + h / 2 * k2[2], zt + h / 2 * k2[3])
        k4 = f(t + h, R + h * k3[0], v + h * k3[1], z + h * k3[2], zt + h * k3[3])
        R = R + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v = v + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z = z + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        zt = zt + h / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        t = t + h
    return z, zt, R, v


def check(tdir, name, modes, phase_per_step):
    data = np.load(os.path.join(tdir, f"transfers_{name}.npz"))
    meta = json.loads(str(data["meta"]))
    bg = CircularLoop(a=meta["a"], k0=meta["winding"], R0=meta["initial_radius"],
                      Rt0=meta["initial_radial_velocity"])
    a, c = bg.a, meta["c"]
    kmax = max(modes)
    steps = int(math.ceil(max(kmax, 8) * (c - a) / phase_per_step))
    t0 = time.time()
    z1, zt1, R1, v1 = rk4_transfers(a, c, bg.R0, bg.Rt0, bg.k0, modes, steps)
    z2, zt2, R2, v2 = rk4_transfers(a, c, bg.R0, bg.Rt0, bg.k0, modes, 2 * steps)
    wall = time.time() - t0
    zr = z2 + (z2 - z1) / 15
    ztr = zt2 + (zt2 - zt1) / 15
    Rr, vr = R2 + (R2 - R1) / 15, v2 + (v2 - v1) / 15
    ks = np.array(modes)
    Zq = zr.astype(complex)
    Ztq = ztr.astype(complex)
    _, lc_q, la_q = modal_rows(bg, c, ks, Zq, Ztq, float(Rr), float(vr))
    Eq = energy_matrices(bg, c, ks, Zq, lc_q, la_q)
    Z64, Zt64 = data["Z"][ks], data["Zt"][ks]
    _, lc_d, la_d = modal_rows(bg, c, ks, Z64, Zt64, meta["terminal_radius"], meta["terminal_radial_rate"])
    Ed = energy_matrices(bg, c, ks, Z64, lc_d, la_d)
    rec = {"placement": name, "modes": modes, "rk4_steps": [steps, 2 * steps], "wall_s": wall,
           "richardson_estimate_of_rk4_error_Z": float(np.max(np.abs(z2 - z1)) / 15),
           "max_abs_diff_Z_quad_vs_float64": float(np.max(np.abs(Zq - Z64))),
           "max_abs_diff_Zt_quad_vs_float64": float(np.max(np.abs(Ztq - Zt64))),
           "terminal_radius_quad_minus_float64": float(Rr) - meta["terminal_radius"], "gains": {}}
    for arm in Eq:
        gq, gd = smallest_singular(Eq[arm]), smallest_singular(Ed[arm])
        rec["gains"][arm] = [{"k": int(k), "quad_rk4": float(x), "float64_dop853": float(y),
                              "rel_diff": float(abs(x - y) / y)} for k, x, y in zip(ks, gq, gd)]
    return rec


if __name__ == "__main__":
    tdir, out = sys.argv[1], sys.argv[2]
    recs = [check(tdir, "short_d0.02", [0, 4, 153, 467, 1575, 2352], 4e-3)]
    if len(sys.argv) > 3:
        for item in sys.argv[3:]:
            name, modes = item.split(":")
            recs.append(check(tdir, name, [int(m) for m in modes.split(",")], 4e-3))
    json.dump({"precision": "np.longdouble (binary128 on linux.vm aarch64)",
               "eps": float(np.finfo(LD).eps), "checks": recs}, open(out, "w"), indent=1)
    for r in recs:
        print(r["placement"], r["rk4_steps"], f"wall {r['wall_s']:.0f}s",
              "rk4err", r["richardson_estimate_of_rk4_error_Z"],
              "dZ", r["max_abs_diff_Z_quad_vs_float64"])
        for arm, rows in r["gains"].items():
            print("  ", arm, [(x["k"], f"{x['quad_rk4']:.10e}", f"{x['rel_diff']:.1e}") for x in rows])
