#!/usr/bin/env python3
"""Route N4: zero-noise baselines of the off-grid calibration test, per input and per candidate grid.

(a) E2_0 with the exact held-out delay supplied; (b) E2_0 at the delay selected from the grid that omits it, both the best
candidate and the parabolic refinement (readings matrix interpolated quadratically in the delay). Truth: each input
integrated alone (N = 384, rtol 1e-13 / 1e-12); model: K = 64, N = 192 basis maps. Also the residual curve near the
minimum (relative to ||y||), to show how flat it is.

usage: python -B n4_offgrid0.py OUT.json MAPS_coarse.npz MAPS_fine.npz TRUTHMAPS.npz
"""
import json
import sys
import time

import numpy as np

import n4_analyze as N


def run(maps_path, truth_path, grid_name):
    me = N.Maps(maps_path)
    tm = np.load(truth_path, allow_pickle=False)
    tmeta = json.loads(str(tm["meta"]))
    dl = me.meta["delays"]
    L, mask = me.L, me.mask("D")
    clusters = {"d84": sorted([n for n in dl if n.startswith("a")], key=lambda n: dl[n]),
                "pi2": sorted([n for n in dl if n.startswith("p")], key=lambda n: dl[n])}
    trues = {"t84a": "d84", "t84b": "d84", "tpia": "pi2", "tpib": "pi2"}
    need = set(clusters["d84"]) | set(clusters["pi2"]) | set(trues)
    tiks = {n: N.E2(me, n, "D") for n in need}
    Qw, Rw = np.linalg.qr(me.wts[:, None] * me.N)
    Tm = me.N @ np.linalg.inv(Rw)
    MT = me.M @ Tm
    Aw = {n: me.A(n, "D") @ Tm for n in need}

    def tread(j, dname):
        blocks = [N.wvec_trunc(tm[f"X_{dname}_OP"][j:j + 1], 4, L), N.wvec_trunc(tm[f"X_{dname}_OQ"][j:j + 1], 4, L),
                  N.wvec_trunc(tm[f"X_{dname}_Rc"][j:j + 1], 3, L), N.wvec_trunc(tm[f"X_{dname}_Ra"][j:j + 1], 3, L),
                  tm[f"X_{dname}_Lc"][j:j + 1][:, None]]
        return np.concatenate(blocks, axis=1)[0][mask]

    rows = []
    for j, tname in enumerate(tmeta["names"]):
        vt = N.wvec_trunc(tm["X_end_v"][j:j + 1], 2, L)[0]
        vn = float(np.linalg.norm(vt))
        for tdel, cl in trues.items():
            cand = clusters[cl]
            dc = np.array([dl[n] for n in cand])
            dtrue = dl[tdel]
            y = tread(j, tdel)
            yn = float(np.linalg.norm(y))
            lo = int(np.searchsorted(dc, dtrue)) - 1
            h = dc[lo + 1] - dc[lo]
            frac = (dtrue - dc[lo]) / h
            r = np.array([float(np.linalg.norm(y - tiks[n].U @ (tiks[n].U.T @ y))) for n in cand])
            i = int(np.argmin(r))
            va = tiks[tdel].solve(y[:, None], np.zeros(1))[0][:, 0]
            vg = tiks[cand[i]].solve(y[:, None], np.zeros(1))[0][:, 0]
            i0 = min(max(i - 1, 0), len(cand) - 3)
            idx3 = [i0, i0 + 1, i0 + 2]
            xs = dc[idx3]
            hh = xs[2] - xs[0]
            u = (xs - xs[1]) / hh
            co = np.polyfit(u, r[idx3] ** 2, 2)
            uv = min(max(-co[1] / (2 * co[0]), u[0]), u[2]) if co[0] > 0 else u[int(np.argmin(r[idx3]))]
            dh = xs[1] + uv * hh
            lag = [np.prod([(dh - xs[m]) / (xs[q] - xs[m]) for m in range(3) if m != q]) for q in range(3)]
            Ah = sum(lag[q] * Aw[cand[idx3[q]]] for q in range(3))
            vr = MT @ np.linalg.lstsq(Ah, y, rcond=None)[0]
            e = lambda v: float(np.linalg.norm(v - vt) / vn)
            rows.append({"grid": grid_name, "input": tname, "true_delay": tdel, "d_true": dtrue,
                         "bracket": [float(dc[lo]), float(dc[lo + 1])], "grid_step": float(h),
                         "true_offset_fraction_of_step": float(frac),
                         "selected_grid_delay": float(dc[i]), "selected_grid_offset": float(dc[i] - dtrue),
                         "selected_refined_delay": float(dh), "selected_refined_offset": float(dh - dtrue),
                         "speed_err_a_known_delay": e(va), "speed_err_b_grid": e(vg), "speed_err_b_refined": e(vr),
                         "extra_err_grid_minus_a": e(vg) - e(va), "extra_err_refined_minus_a": e(vr) - e(va),
                         "residual_rel_at_selected_and_neighbours": [float(r[k] / yn) for k in range(max(i - 1, 0), min(i + 2, len(cand)))],
                         "residual_rel_at_true_delay": float(np.linalg.norm(y - tiks[tdel].U @ (tiks[tdel].U.T @ y)) / yn)})
            print(json.dumps({k: v for k, v in rows[-1].items() if k not in ("bracket",)}), flush=True)
    return rows, {maps_path: N.sha(maps_path)}


if __name__ == "__main__":
    t0 = time.time()
    out, mc, mf, tp = sys.argv[1:5]
    res = {"doc": __doc__, "rows": [], "inputs": {tp: N.sha(tp)}}
    for path, name in ((mc, "coarse"), (mf, "uniform_1e-6")):
        rws, h = run(path, tp, name)
        res["rows"] += rws
        res["inputs"].update(h)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)
