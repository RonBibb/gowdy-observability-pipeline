"""Stability of the low-mode singular values across the ladder (criterion S(ii)).

For each N and class, all singular pairs of the two-full-metric block are computed from the Gram matrix
(eigh); the smallest singular value whose right vector has mass >= 0.9 on |k| <= 16 is tracked, together
with the smallest singular value of the block restricted to |k| <= 16 inputs.
Usage: python -B lowmode_check.py <tag> [channel_set] > out.json
"""
import json
import platform
import sys
import time

import numpy as np

from ladder_analyze import load_class, admissible_basis, matrix_for, mode_of

if __name__ == "__main__":
    tag = sys.argv[1]
    cs = sys.argv[2] if len(sys.argv) > 2 else "two_full_metrics"
    t0 = time.time()
    data = {}
    for r in range(3):
        inputs, cols, k_union = load_class(tag, r, 0)
        E, labels = admissible_basis(inputs, r)
        data[r] = (labels, {ch: E.T @ v for ch, v in cols.items()})
    rows = []
    for N in (16, 32, 64, 128, 256, 512, 1024, 2048):
        best = None
        for r, (labels, adm) in data.items():
            modes = np.array([mode_of(l) for l in labels])
            sel = modes <= N
            A = matrix_for(adm, cs, sel)
            G = A.conj().T @ A
            w, V = np.linalg.eigh(G)
            low = modes[sel] <= 16
            mass = np.sum(np.abs(V[low, :]) ** 2, axis=0)
            idx = np.nonzero(mass >= 0.9)[0]
            if len(idx):
                j = idx[np.argmin(w[idx])]
                cand = (float(np.sqrt(max(w[j], 0))), r, float(mass[j]),
                        int(modes[sel][np.argmax(np.abs(V[:, j]))]))
                if best is None or cand[0] < best[0]:
                    best = cand
        rows.append({"N": N, "smallest_low_mode_sigma": best[0], "class": best[1], "low_mass": best[2],
                     "dominant_mode": best[3]})
    out = {"platform": platform.platform(), "tag": tag, "channel_set": cs, "rows": rows,
           "wall_seconds": time.time() - t0}
    print(json.dumps(out, indent=1))
