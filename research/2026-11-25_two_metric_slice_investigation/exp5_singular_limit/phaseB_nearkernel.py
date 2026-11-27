"""Refinement test of the orbit-only near-kernel at the k = 32 node placement (d3).

Recomputes the responses for inputs k = 0..40 at three settings (production cfl 1 / nseq 16; cfl 0.25 / nseq 16;
32 angles) and re-solves the window |k -+ 32| <= 6 by direct SVD in float64 and mpmath (dps 40), for the orbit-only
set and both full metrics. A genuine eps^2-order gain must agree across settings far below its own size.
Also repeats the window at amplitude eps/2 (gain should scale as eps^2 if it is the second-order coupling).
"""
import json
import time

import numpy as np

import phaseB as pb

t0 = time.time()
d = pb.node_delay(32)
kvec = np.arange(0, 41)
out = {"d": d, "settings": {}}
for label, kw in (("production_cfl1_nseq16", {}), ("cfl0.25_nseq16", {"cfl": 0.25}), ("ns32", {"ns": 32})):
    raw = pb.observe_chunk(kvec, d, **kw)
    if label == "ns32":
        J = (raw["OP"].shape[-1] - 1)//2
        raw = {k: (v[:, J - 8:J + 9] if k in pb.CHANNELS else v) for k, v in raw.items() if k != "phys"}
    out["settings"][label] = {s: pb.window_svd(raw, 40, 32, 6, s, use_mp=True) for s in ("O1", "O2")}
eps_saved = pb.EPS
pb.EPS = eps_saved/2
raw = pb.observe_chunk(kvec, d)
out["half_amplitude"] = {"eps": pb.EPS, **{s: pb.window_svd(raw, 40, 32, 6, s, use_mp=True) for s in ("O1", "O2")}}
pb.EPS = eps_saved
out["seconds"] = time.time() - t0
print(json.dumps(out, indent=1))
