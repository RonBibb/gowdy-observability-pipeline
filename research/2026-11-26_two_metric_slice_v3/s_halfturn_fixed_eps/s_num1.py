"""Route S, order-1 check: sigma_min of Omega Eff' Omega^{-1} (order-1 weights) on 6B's K = 1024 finite sections
(floating point), to compare with RS's certified order-1 core and complement. usage: python -B s_num1.py OUT.json NPZ EPS K1 ...
"""
import json
import math
import sys
import time

import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
from s_hiband import float_consts  # noqa: E402


def numfloor1(out, npz, eps_s, Ks):
    t0 = time.time()
    eps = float(eps_s)
    F = float_consts()
    z = np.load(npz)
    K, M = int(z["K"]), int(z["M"])
    nm = 2 * M + 1
    nrow = 4 * nm + 1
    rowm = np.zeros(nrow, int)
    chan = np.empty(nrow, dtype=object)
    for co, name in enumerate(("OP", "OQ", "Rc")):
        rowm[co * nm:(co + 1) * nm] = np.arange(-M, M + 1)
        chan[co * nm:(co + 1) * nm] = name
    chan[3 * nm] = "Lc"
    rowm[3 * nm + 1:] = np.arange(-M, M + 1)
    chan[3 * nm + 1:] = "Ra"
    colk = np.concatenate([np.arange(-K, K + 1), np.arange(-K, K + 1)])
    colc = np.array(["P"] * (2 * K + 1) + ["Q"] * (2 * K + 1))
    odd_r = (rowm % 2 == 1) & (chan != "Lc")
    ev_r = (rowm % 2 == 0) & (chan != "Lc")
    r_pq = odd_r & np.isin(chan, ["OP", "Rc", "OQ"])
    r_rao, r_rae = odd_r & (chan == "Ra"), ev_r & (chan == "Ra")
    cod, cev = colk % 2 == 1, colk % 2 == 0
    R0 = z["R0"][np.ix_(r_pq, cod)]
    nrm2 = np.sum(np.abs(R0) ** 2, axis=0)
    R0p = R0.conj().T / nrm2[:, None]
    gram_off = float(np.abs(R0.conj().T @ R0 - np.diag(nrm2)).max())
    R1 = z["R1"]
    R1pq, Ra1_oe, Ra1_eo = R1[np.ix_(r_pq, cev)], R1[np.ix_(r_rao, cev)], R1[np.ix_(r_rae, cod)]
    del R1
    Ra2_ee = z["R2"][np.ix_(r_rae, cev)]
    v = R0p @ R1pq
    W = Ra2_ee - Ra1_eo @ v
    resid = R1pq - R0 @ v
    # leading forms as matrices on the same rows and columns
    a, c, e5 = 2.0, 2 + math.pi / 2, math.exp(0.2)
    ko, ke = colk[cod], colk[cev]
    co, ce = colc[cod], colc[cev]
    v0 = np.zeros_like(v)
    rho0 = np.zeros((int(r_pq.sum()), int(cev.sum())), complex)
    rpq_m, rpq_c = rowm[r_pq], chan[r_pq]
    rc_row = {int(mm): i for i, (mm, ch) in enumerate(zip(rpq_m, rpq_c)) if ch == "Rc"}
    oidx = {(str(cc), int(kk)): i for i, (cc, kk) in enumerate(zip(co, ko))}
    for j, (cc, kk) in enumerate(zip(ce, ke)):
        if kk == 0:
            continue
        sk = (-1) ** (abs(int(kk)) // 2)
        for sg in (1, -1):
            m = int(kk) + sg
            if abs(m) > K:
                continue
            if cc == "Q":
                v0[oidx[("P", m)], j] = sg * 1j * F["c0"]
            else:
                v0[oidx[("P", m)], j] = -c * F["p1c"] / 2
                v0[oidx[("Q", m)], j] = -sg * 1j * e5 * math.sqrt(a) * F["I"] / 2
                rho0[rc_row[m], j] = -sg * 1j * math.sqrt(a * c) * F["p1c"] * sk
    W0 = Ra2_ee - Ra1_eo @ v0
    rc_rows = np.array([ch == "Rc" for ch in rpq_c])
    sv = lambda X: np.linalg.svd(X, compute_uv=False)
    br = lambda q: np.sqrt(1.0 + q.astype(float) ** 2)
    wA, wB, wC = br(rowm[r_rao]), br(rowm[r_pq]), br(rowm[r_rae])
    rows = []
    for K1 in Ks:
        msk = (np.abs(ke) >= K1) & (np.abs(ke) <= K - 2)
        mP = msk & (ce == "P")
        wi = 1.0 / br(ke[msk])
        Effp = np.vstack([eps * (wA[:, None] * Ra1_oe[:, msk]) * wi, eps * (wB[:, None] * resid[:, msk]) * wi,
                          eps ** 2 * (wC[:, None] * W[:, msk]) * wi])
        Eff0 = np.vstack([eps * Ra1_oe[:, msk], eps * resid[:, msk], eps ** 2 * W[:, msk]])
        row = {"K1": K1, "n_cols": int(msk.sum()), "order1_Effprime_sigma_min_over_eps2": float(sv(Effp)[-1] / eps ** 2),
               "order0_Effprime_sigma_min_over_eps2": float(sv(Eff0)[-1] / eps ** 2)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    # order-1 weighted v = R0+ R1pq: rows odd modes (P, Q) weighted <m>, columns even <k>
    vw = (np.sqrt(1.0 + colk[cod].astype(float) ** 2)[:, None] * v) / np.sqrt(1.0 + colk[cev].astype(float) ** 2)[None, :]
    bandc = np.abs(colk[cev]) <= K - 2
    res = {"npz": npz, "eps": eps, "K": K, "order_s": 1, "rows": rows, "norm_v_order1_all_even": float(sv(vw[:, bandc])[0]),
           "wall_s": time.time() - t0, "label": "numerically observed (6B's K = 1024 expansion, complex basis, both sectors), "
           "order-1 weights <m> on every output row and 1/<k> on inputs; finite sections, so these are upper bounds for "
           "the infinite-section minima"}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({x: y for x, y in res.items() if x != "rows"}))




if __name__ == "__main__":
    numfloor1(sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]])
