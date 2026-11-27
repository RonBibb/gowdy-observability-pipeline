"""Route S, S-c route: the first-order effective operator that carries the subset floor.

From 6B's expansion (sector E, order-zero norms; T1's assembler, imported read-only) the order-j matrices A_j are
recovered exactly from A(eps) = A0 + eps A1 + eps^2 A2 at eps = 0, 1, -1. With e/o the parity of input and output modes:
  R0+ : per-column least squares of A0 on odd inputs (OP, Rc, OQ rows; disjoint column supports),
  R1pq: A1 from even inputs to odd-mode OP, Rc, OQ rows (first-order fields),
  Ra1_oe: A1 from even inputs to odd-mode Ra rows (explicit), Ra1_eo: A1 from odd inputs to even-mode Ra rows (explicit),
  Ra2_ee: A2 from even inputs to even-mode Ra rows (explicit),
  W = Ra2_ee - Ra1_eo R0+ R1pq.
Reported: sigma_min / eps^2 of
  Eff  = [eps Ra1_oe ; eps^2 W]                       (the two-scale effective operator of DERIVATION section 8),
  Eff' = [eps Ra1_oe ; eps (I - R0 R0+) R1pq ; eps^2 W]  (plus the first-order residual that R0 cannot cancel),
to compare with the subset floor sigma_min(odd + even Ra) = 4.1639 eps^2; also ||R1pq||, ||R0+||, ||Ra1||, ||W||.

usage: python -B s_weff.py OUT.json EPS K [E|O]
"""
import json
import sys
import time

import numpy as np
import scipy.linalg as sl

V3 = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3"
sys.path.insert(0, f"{V3}/t1_asymptotic_targets")
import t1_big_speed as B  # noqa: E402


def main(out, eps, K, sector="E"):
    t0 = time.time()
    if sector == "E":
        asm = lambda e: B.assemble(K, e)
    else:
        sys.path.insert(0, f"{V3}/s_halfturn_fixed_eps")
        import s_cfloor as CFL
        asm = lambda e: CFL.assemble_O(K, e)[:5]
    Ap, colk, colc, rowm, rowLc = asm(1.0)
    Am = asm(-1.0)[0]
    Az = asm(0.0)[0]
    A0 = Az.toarray()
    A1 = ((Ap - Am) / 2).toarray()
    A2 = ((Ap + Am) / 2 - Az).toarray()
    M = K + 2
    blk = 2 * M + 1
    nrow = A0.shape[0]
    chan = np.full(nrow, "Lc", dtype=object)
    for co, name in enumerate(("OP", "OQ", "Rc", "Ra")):
        chan[co * blk:(co + 1) * blk] = name
    rev = (rowm.astype(int) % 2 == 0) & ~rowLc
    rod = (rowm.astype(int) % 2 == 1)
    cev = colk % 2 == 0
    cod = ~cev
    r_odd_pq = rod & np.isin(chan, ["OP", "Rc", "OQ"])
    r_odd_ra = rod & (chan == "Ra")
    r_ev_ra = rev & (chan == "Ra")
    # the eps = 0 map has no Ra rows and keeps parity
    chk0 = float(np.abs(A0[np.ix_(chan == "Ra", np.ones(len(colk), bool))]).max())
    R0 = A0[np.ix_(r_odd_pq, cod)]
    nrm2 = np.sum(R0 ** 2, axis=0)
    R0p = (R0 / nrm2).T
    gram_off = R0.T @ R0 - np.diag(nrm2)
    R1pq = A1[np.ix_(r_odd_pq, cev)]
    Ra1_oe = A1[np.ix_(r_odd_ra, cev)]
    Ra1_eo = A1[np.ix_(r_ev_ra, cod)]
    Ra2_ee = A2[np.ix_(r_ev_ra, cev)]
    W = Ra2_ee - Ra1_eo @ (R0p @ R1pq)
    resid = R1pq - R0 @ (R0p @ R1pq)
    sv = lambda X: sl.svdvals(X)
    ceQ = (colc[cev] == "Q")
    # 6B's lemma: the first-order odd readings of even-Q inputs lie in the range of R0, so (I - R0 R0+) R1pq vanishes there
    resid_evenQ = float(sv(resid[:, ceQ])[0]) if ceQ.any() else None
    resid_evenP_min = float(sv(resid[:, ~ceQ])[-1]) if (~ceQ).any() else None
    resid_evenP_max = float(sv(resid[:, ~ceQ])[0]) if (~ceQ).any() else None
    Eff = np.vstack([eps * Ra1_oe, eps ** 2 * W])
    Effp = np.vstack([eps * Ra1_oe, eps * resid, eps ** 2 * W])
    s1, s2 = sv(Eff), sv(Effp)
    res = {"eps": eps, "K": K, "sector": sector, "check_A0_Ra_rows_max": chk0, "check_R0_columns_orthogonal": float(np.abs(gram_off).max()),
           "norm_R1pq": float(sv(R1pq)[0]), "norm_R0plus": float(1 / np.sqrt(nrm2.min())), "norm_Ra1_oe": float(sv(Ra1_oe)[0]),
           "norm_Ra1_eo": float(sv(Ra1_eo)[0]), "norm_W": float(sv(W)[0]), "norm_resid": float(sv(resid)[0]),
           "Eff_sigma_min_over_eps2": float(s1[-1] / eps ** 2), "Effprime_sigma_min_over_eps2": float(s2[-1] / eps ** 2),
           "W_sigma_min": float(sv(W)[-1]), "resid_on_evenQ_norm": resid_evenQ, "resid_on_evenP_sigma_min": resid_evenP_min,
           "resid_on_evenP_norm": resid_evenP_max, "wall_s": time.time() - t0, "doc": __doc__.split("\n\n")[0]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "E")
