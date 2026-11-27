"""Route 6B: per-mode expansion readings for inputs with lo <= |k| <= hi (both signs, both channels), saved compactly
(no dense matrix), for extending an existing assembly to larger K.

usage: python -B r6b_chunks.py lo hi step d OUT.npz
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, ".")
import r6b_expand as X          # noqa: E402


def main():
    lo, hi, step = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    d = float(eval(sys.argv[4], {"pi": math.pi}))
    out = sys.argv[5]
    c = X.A0 + d
    t0 = time.time()
    store = {"chans": [], "ks": []}
    for name in ("OP", "OQ", "Rc", "Ra"):
        for j in range(3):
            store[f"{name}{j}"] = []
    store["Lc"] = []
    log = []
    for a in range(lo, hi + 1, step):
        b = min(a + step - 1, hi)
        chans, ks = [], []
        for k in range(a, b + 1):
            for sgn in (1, -1):
                for ch in (0, 1):
                    chans.append(ch)
                    ks.append(sgn * k)
        ms = X.ModeSet(chans, ks)
        (cc, y), = X.integrate(ms, [c])
        X.CHECK["dropped"] = 0.0
        ms.rhs(cc, y, check=True)
        rd = ms.readings(cc, y, check=True)
        store["chans"].append(ms.chans)
        store["ks"].append(ms.ks)
        for name in ("OP", "OQ", "Rc", "Ra"):
            for j in range(3):
                store[f"{name}{j}"].append(rd[name][j])
        store["Lc"].append(np.stack(rd["Lc"], axis=1))
        rec = {"chunk": [a, b], "N": ms.N, "nfev": ms.nfev, "dropped_max": X.CHECK["dropped"], "t": round(time.time() - t0, 1)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
    np.savez(out, d=d, c=c, **{k: np.concatenate(v) for k, v in store.items()})
    json.dump({"lo": lo, "hi": hi, "d": d, "log": log, "wall_s": time.time() - t0}, open(out.replace(".npz", "_meta.json"), "w"))


if __name__ == "__main__":
    main()
