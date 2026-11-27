"""Route S, wave B: check of the k = 0 deviation vectors used by s_ri.py against 6B's complex-basis matrices (floating
point, numerically observed). Compares (W - W0) e_j, (rho - rho0) e_h0, rho0* (rho - rho0) e_h0 and W0* (W - W0) e_j,
built from 6B's R0, R1, R2 with the symbol of DERIVATION_S.md 10.2, with the trigonometric coefficients that s_ri.py
builds from the validated enclosures of s_lowfields.py.

usage: python -B s_richeck.py OUT.json NPZ LOWFIELDS.json
"""
import json
import math
import sys

import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402


def main(out, npz, lowf):
    F = HB.float_consts()
    a, c, e5 = 2.0, 2 + math.pi / 2, math.exp(0.2)
    c0, p1, I_ = F["c0"], F["p1c"], F["I"]
    L = json.load(open(lowf))
    f0 = {r["m"]: r for r in L["fields"] if r["k"] == 0}
    mid = lambda x: 0.5 * (x[0] + x[1])
    # s_ri's coefficients (floating point, midpoints)
    dP, dQ, drho = {"g": {}, "h": {}}, {"g": {}, "h": {}}, {}
    for mm in (1, -1):
        sg = 1 if mm == 1 else -1
        v = f0[mm]["v"]
        dP["g"][mm] = 1j * (mid(v["Pg"]) - sg * c0)
        dQ["g"][mm] = mid(v["Qg"])
        dP["h"][mm] = mid(v["Ph"]) + c * p1 / 2
        dQ["h"][mm] = 1j * (mid(v["Qh"]) + sg * e5 * math.sqrt(a) * I_ / 2)
        drho[mm] = 1j * (mid(f0[mm]["rho_im"]) + sg * math.sqrt(a * c) * p1)

    def shift(coef, kind):
        o = {}
        for mm, cv in coef.items():
            up_, dn_ = (cv / 2j, -cv / 2j) if kind == "s" else (cv / 2, cv / 2)
            o[mm + 1] = o.get(mm + 1, 0) + up_
            o[mm - 1] = o.get(mm - 1, 0) + dn_
        return o

    dW = {}
    for j in ("g", "h"):
        sP, cQ = shift(dP[j], "s"), shift(dQ[j], "c")
        dW[j] = {mm: -2 * a * (sP.get(mm, 0) - e5 * cQ.get(mm, 0)) for mm in set(sP) | set(cQ)}
    su = shift(drho, "s")
    R = {mm: 2 * math.sqrt(a * c) * p1 * (1 if (abs(mm) // 2) % 2 == 0 else -1) * cv for mm, cv in su.items()}
    # 6B's matrices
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
    r_rae = ev_r & (chan == "Ra")
    cod = colk % 2 == 1
    sel = (colk % 2 == 0) & (np.abs(colk) <= 4)
    R0 = z["R0"][np.ix_(r_pq, cod)]
    nrm2 = np.sum(np.abs(R0) ** 2, axis=0)
    R0p = R0.conj().T / nrm2[:, None]
    R1 = z["R1"]
    R1pq, Ra1_eo = R1[np.ix_(r_pq, sel)], R1[np.ix_(r_rae, cod)]
    del R1
    Ra2 = z["R2"][np.ix_(r_rae, sel)]
    v = R0p @ R1pq
    W = Ra2 - Ra1_eo @ v
    ko, co = colk[cod], colc[cod]
    ke, ce = colk[sel], colc[sel]
    rpq_m, rpq_c = rowm[r_pq], chan[r_pq]
    rc_rows = np.array([ch == "Rc" for ch in rpq_c])
    rc_row = {int(mm): i for i, (mm, ch) in enumerate(zip(rpq_m, rpq_c)) if ch == "Rc"}
    oidx = {(str(cc), int(kk)): i for i, (cc, kk) in enumerate(zip(co, ko))}
    v0 = np.zeros_like(v)
    rho0 = np.zeros((int(r_pq.sum()), int(sel.sum())), complex)
    for j, (cc, kk) in enumerate(zip(ce, ke)):
        sk = (-1) ** (abs(int(kk)) // 2)
        for sg in (1, -1):
            m = int(kk) + sg
            if cc == "Q":
                v0[oidx[("P", m)], j] = sg * 1j * c0
            else:
                v0[oidx[("P", m)], j] = -c * p1 / 2
                v0[oidx[("Q", m)], j] = -sg * 1j * e5 * math.sqrt(a) * I_ / 2
                rho0[rc_row[m], j] = -sg * 1j * math.sqrt(a * c) * p1 * sk
    W0 = Ra2 - Ra1_eo @ v0
    ra_m = rowm[r_rae]
    res = {"rows": []}
    for j, cc in (("g", "Q"), ("h", "P")):
        col = int(np.where((ke == 0) & (ce == cc))[0][0])
        dWv = W[:, col] - W0[:, col]
        got = {int(mm): complex(dWv[i]) for i, mm in enumerate(ra_m) if abs(dWv[i]) > 1e-12}
        mine = {int(mm): complex(cv) for mm, cv in dW[j].items()}
        diff = max(abs(got.get(mm, 0) - mine.get(mm, 0)) for mm in set(got) | set(mine))
        # W0* (W - W0) e_j on the band columns |k| <= 4
        w0s = W0.conj().T @ dWv
        rP, kp = F["rhoP"], F["kap"]
        wg = {0: a * (rP - e5), 2: -a * (rP + e5) / 2, -2: -a * (rP + e5) / 2}
        wh = {2: a * kp / 2j, -2: -a * kp / 2j}
        conv = lambda f, g_: {m1 + m2: 0 for m1 in f for m2 in g_}
        prod = {}
        for name, wf in (("Q", wg), ("P", wh)):
            o = {}
            for m1, c1 in wf.items():
                for m2, c2 in mine.items():
                    o[m1 + m2] = o.get(m1 + m2, 0) + c1 * c2
            prod[name] = o
        w0s_6b = {(str(ce[i]), int(ke[i])): complex(w0s_i) for i, w0s_i in enumerate(W0.conj().T @ dWv)}
        diff_w0s = max(abs(w0s_6b.get((nm_, mm), 0) - cv) for nm_ in ("Q", "P") for mm, cv in prod[nm_].items() if abs(mm) <= 4)
        res["rows"].append({"j": j, "max_abs_diff_W0star_dW_pointwise_vs_6B": diff_w0s,
                            "dW_6B": {str(k_): [v_.real, v_.imag] for k_, v_ in got.items()},
                            "dW_s_ri": {str(k_): [v_.real, v_.imag] for k_, v_ in mine.items()}, "max_abs_diff_dW": diff,
                            "W0star_dW_6B": {f"{ce[i]}{int(ke[i])}": [w0s[i].real, w0s[i].imag] for i in range(len(ke)) if abs(w0s[i]) > 1e-12}})
    colh = int(np.where((ke == 0) & (ce == "P"))[0][0])
    dr = R1pq[rc_rows, colh] - rho0[rc_rows, colh]
    rc_m = rpq_m[rc_rows]
    got_r = {int(mm): complex(dr[i]) for i, mm in enumerate(rc_m) if abs(dr[i]) > 1e-12}
    res["drho_6B"] = {str(k_): [v_.real, v_.imag] for k_, v_ in got_r.items()}
    res["drho_s_ri"] = {str(k_): [complex(v_).real, complex(v_).imag] for k_, v_ in drho.items()}
    res["max_abs_diff_drho"] = max(abs(got_r.get(mm, 0) - drho.get(mm, 0)) for mm in set(got_r) | set(drho))
    # rho0* drho: rho0 as a matrix on the band, adjoint applied to the deviation (restricted to the Rc rows)
    r0s = rho0[rc_rows][:, :].conj().T @ dr
    res["rho0star_drho_6B"] = {f"{ce[i]}{int(ke[i])}": [r0s[i].real, r0s[i].imag] for i in range(len(ke)) if abs(r0s[i]) > 1e-12}
    res["rho0star_drho_s_ri"] = {str(k_): [complex(v_).real, complex(v_).imag] for k_, v_ in R.items()}
    r0s_map = {int(ke[i]): complex(r0s[i]) for i in range(len(ke)) if ce[i] == "P"}
    res["max_abs_diff_rho0star_drho"] = max(abs(r0s_map.get(mm, 0) - R.get(mm, 0)) for mm in set(r0s_map) | set(R))
    res["label"] = "numerically observed (6B's K = 1024 expansion); checks the construction of s_ri's y and F vectors"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
