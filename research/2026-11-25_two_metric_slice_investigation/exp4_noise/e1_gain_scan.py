"""E1: exact per-mode transfers for every Fourier mode 0..K_max at each placement (circular loop).

Stores raw transfers (Z, Z_t) so every derived quantity (energy-normalized gains, whitened noise
amplification) is recomputed from the same data. Resumable: a placement with an existing .npz is skipped.

usage: python -B e1_gain_scan.py OUTDIR [workers]
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq

from gowdy_core import CircularLoop, modal_transfers

OFFSETS = (-1e-1, -3e-2, -1e-2, -3e-3, -1e-3, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def placements():
    out = [("short_d0.02", 1.6, {"d": 0.02}, 8192),
           ("irrational_pi_sqrt2_over_24", 1.6, {"d": math.pi * math.sqrt(2) / 24}, 4096),
           ("psi_half_pi", 1.6, {"psi": math.pi / 2}, 4096),
           ("psi_pi", 1.6, {"psi": math.pi}, 4096)]
    for delta in OFFSETS:
        out.append((f"psi_pi_times_1{delta:+.0e}", 1.6, {"psi": math.pi * (1 + delta)}, 4096))
    out.append(("control_a4_psi_pi", 4.0, {"psi": math.pi}, 4096))
    # Added after the coordinator relayed Experiment 2 (a=4, psi=pi/2 floor 0.074) and after my own psi=pi/2 run
    # showed a small terminal radius: separate the W_d=-I collinearity from a small R(c).
    out.append(("control_a4_psi_half_pi", 4.0, {"psi": math.pi / 2}, 4096))
    out.append(("psi_half_pi_Rt1.28", 1.6, {"psi": math.pi / 2, "Rt0": 1.28}, 4096))
    return out


def delay_for(bg, spec):
    if "d" in spec:
        return float(spec["d"])
    target = spec["psi"]
    upper = 1.5 * target / bg.k0
    return brentq(lambda d: bg.connection_angle(bg.a + d)[0] - target, 1e-6, upper, xtol=1e-15)


def run(item):
    name, a, spec, kmax, outdir, rtol = item
    path = os.path.join(outdir, f"transfers_{name}.npz")
    if os.path.exists(path):
        return name, "cached"
    bg = CircularLoop(a=a, k0=4, R0=0.32, Rt0=spec.get("Rt0", 0.0))
    d = delay_for(bg, spec)
    c = bg.a + d
    psi, Rc, Rtc = bg.connection_angle(c)
    ks = np.arange(kmax + 1)
    t0 = time.time()
    Z, Zt, Rc2, Rtc2, nfev = modal_transfers(bg, c, ks, rtol=rtol)
    wall = time.time() - t0
    meta = {"name": name, **bg.describe(), "delay": d, "c": c, "psi": psi,
            "psi_over_pi": psi / math.pi, "terminal_radius": Rc, "terminal_radial_rate": Rtc,
            "terminal_radius_modal": Rc2, "rtol": rtol, "kmax": kmax, "nfev": nfev,
            "wall_s": wall}
    np.savez(path, ks=ks, Z=Z, Zt=Zt, meta=json.dumps(meta))
    return name, meta


if __name__ == "__main__":
    outdir = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-12
    os.makedirs(outdir, exist_ok=True)
    items = [(n, a, s, k, outdir, rtol) for n, a, s, k in placements()]
    items.sort(key=lambda it: (("d" not in it[2]), it[3]))
    with Pool(workers) as pool:
        for name, meta in pool.imap_unordered(run, items):
            print(name, meta if isinstance(meta, str) else
                  {k: meta[k] for k in ("delay", "psi_over_pi", "terminal_radius", "wall_s")},
                  flush=True)
