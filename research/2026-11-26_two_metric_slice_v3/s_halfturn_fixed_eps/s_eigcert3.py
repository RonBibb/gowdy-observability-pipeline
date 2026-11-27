"""Route S, wave D: a verified smallest-eigenvalue bound for the final matrix of s_ub3.py (same H, same enclosure), in
place of the interval LDL*, whose widths grow through the elimination of a matrix with condition ~1e9.

With Hs the congruence-scaled point matrix and Es its entrywise enclosure radius (s_ub3.py), every Hermitian H_true in
[Hs - Es, Hs + Es] has lambda_min(H_true) >= lambda_min(Hs) - ||Es||_inf (Weyl; ||E||_2 <= ||Es||_inf for |E| <= Es,
Es symmetric). For lambda_min(Hs): with a float eigendecomposition Hs ~ V L V^*, all L > 0,
  lambda_min(Hs) >= min(L) (1 - ||V^* V - I||_2) - ||Hs - V L V^*||_2      (Ostrowski for V L V^*, then Weyl),
where both norms are bounded by Frobenius norms of the computed matrices plus their a priori rounding bounds
2 gamma_{n+2} |A||B|. All final sums are taken in interval arithmetic and rounded outward.

usage: python -B s_eigcert3.py OUT.json DUMP.npz K_r mu [mu ...]
"""
import json
import sys

import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_ub3 as UB  # noqa: E402
from mpmath import iv  # noqa: E402

U = UB.U


def frob_up(A):
    return float(UB.hi(iv.sqrt(sum(iv.mpf(float(x)) ** 2 for x in np.abs(A).ravel()))))


def build(dump, KR, mu):
    """the same Hs, Es as s_ub3.main (copied construction)"""
    d = np.load(dump)
    n, eps = int(d["n"]), float(d["eps"])
    eps_s = "3e-4" if abs(eps - 3e-4) < 1e-12 else "1e-4"
    TINY = 2.0 ** -1022
    for key in ("Gmr", "Gmi", "Grr", "Gri", "Fmr", "Fmi", "Frr", "Fri"):
        a_ = np.abs(d[key])
        assert np.all(np.isfinite(a_)) and not np.any((a_ > 0) & (a_ < TINY)) and np.all(a_ < 1e300), key
    widen = lambda r: r * (1 + 4 * U) + 2.0 ** -1060
    m2 = 2 * n
    Gm = d["Gmr"] + 1j * d["Gmi"]
    Gr = widen(d["Grr"]) + widen(d["Gri"])
    for i in range(m2):
        Gm[i, i] = Gm[i, i].real
    dg = np.sqrt(Gm.diagonal().real)
    Ds = 1 / dg
    Gs = Gm * Ds[:, None] * Ds[None, :]
    Grs = (Gr * Ds[:, None] * Ds[None, :]) * (1 + 8 * U) + 4 * U * np.abs(Gs)
    rsum = Grs.sum(axis=1) * (1 + m2 * U * 2)
    Gu = (Gs + Gs.conj().T) / 2
    Gu = Gu + np.diag(rsum + 4 * U * np.abs(np.diag(Gu)))
    K1 = int(d["K1"])
    ks = list(range(-(K1 - 2), K1 - 1, 2))
    aug = np.array([abs(k) <= KR for k in ks for _ in ("g", "h")])
    Fm = d["Fmr"] + 1j * d["Fmi"]
    Fr = widen(d["Frr"]) + widen(d["Fri"])
    mu2 = float(UB.hi((iv.mpf(mu) * iv.mpf(eps_s) ** 2) ** 2))
    Lm = np.zeros((m2, m2), complex)
    Lr = np.zeros((m2, m2))
    Lm[:n, :n] = Fm - np.diag(np.where(aug, mu2, 0.0))
    Lr[:n, :n] = Fr + 4 * U * np.abs(Lm[:n, :n]) + np.diag(np.where(aug, 2 * U * (np.abs(Fm.diagonal()) + mu2), 0.0))
    for i in range(n):
        Lm[i, n + i] = Lm[n + i, i] = 1.0
    Ls = Lm * dg[:, None] * dg[None, :]
    Lrs = Lr * dg[:, None] * dg[None, :] * (1 + 8 * U) + 4 * U * np.abs(Ls)
    DL = Lrs.sum(axis=1) * (1 + m2 * U * 2)
    DL = DL + 4 * U * (np.abs(Ls.diagonal()) + DL)
    Le = (Ls + Ls.conj().T) / 2 - np.diag(DL)
    T = Gu @ Le
    H = Gu + T @ Gu
    H = (H + H.conj().T) / 2
    cg = 2 * UB.gam(m2)
    Eb = cg * (np.abs(Gu) @ np.abs(Le) @ np.abs(Gu) + np.abs(T) @ np.abs(Gu)) + 8 * U * np.abs(H)
    Eb = np.maximum(Eb, Eb.T) * 1.01 + 1e-300
    dh = 1 / np.sqrt(np.abs(H.diagonal().real))
    Hs = H * dh[:, None] * dh[None, :]
    Es = Eb * dh[:, None] * dh[None, :] * 1.01 + 8 * U * np.abs(Hs)
    Hs = (Hs + Hs.conj().T) / 2
    return Hs, Es, float(d["s"]), eps, K1


def main(out, dump, KR, mus):
    rows = []
    for mu in mus:
        Hs, Es, s_, eps, K1 = build(dump, KR, mu)
        m = len(Hs)
        L, V = np.linalg.eigh(Hs)
        cg = 2 * UB.gam(m)
        inflate = 1 + 4 * UB.gam(m)        # the bound matrices below are themselves computed in floating point
        aV, aVh = np.abs(V), np.abs(V.conj().T)
        # F = V^* V - I
        VV = V.conj().T @ V
        Fb = frob_up(VV - np.eye(m)) + frob_up((cg * (aVh @ aV) + 2 * U) * inflate)
        # R = Hs - V L V^*: VL = fl(V diag(L)) carries |fl(VL) - VL| <= u |V| |L| (complex times real), then the product
        # and the subtraction; R_true - R_f is bounded by u|V||L||V^*| + cg|fl(VL)||V^*| + 2u(|Hs| + |fl(VL V^*)|)
        VL = V * L[None, :]
        P = VL @ V.conj().T
        R = Hs - P
        aVL = np.abs(VL)
        absVLtrue = (aV * np.abs(L)[None, :]) * (1 + 2 * U)
        Rbound = (U * (absVLtrue @ aVh) + cg * (aVL @ aVh) + 2 * U * (np.abs(Hs) + np.abs(P))) * inflate
        Rb = frob_up(R) + frob_up(Rbound)
        # Es bounds the complex modulus of the entrywise error (each a priori term is a modulus bound: 2 gamma_{n+2}|A||B|
        # for complex products, u-multiples for additions and the diagonal scaling); conservatively, also allow the
        # componentwise-box reading (modulus <= sqrt(2) Es) and take the symmetric envelope of Es and Es^T
        Env = np.maximum(Es, Es.T) * np.sqrt(2) * (1 + 4 * U)
        Einf = float(UB.hi(max(sum(iv.mpf(float(x)) for x in row) for row in Env)))
        lmin = float(L.min())
        pen_orth = float(UB.hi(iv.mpf(abs(lmin)) * iv.mpf(Fb)))
        lb = iv.mpf(lmin) * (1 - iv.mpf(Fb)) - iv.mpf(Rb) - iv.mpf(Einf) if lmin > 0 else iv.mpf(lmin) - iv.mpf(Rb) - iv.mpf(Einf)
        ok = bool(lmin > 0 and Fb < 1 and UB.lo(lb) > 0)
        r = {"s_over_eps2": s_, "mu_over_eps2": mu, "K_r": KR, "ub_ldl_certified_pd": ok, "certified_by": "verified eigenvalue bound (Codex checks)",
             "lambda_min_float_estimate": lmin, "orthogonality_defect_upper": Fb, "orthogonality_penalty_upper": pen_orth,
             "residual_penalty_upper": Rb, "enclosure_penalty_upper": Einf, "signed_margin_lower": float(UB.lo(lb))}
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump({"dump": dump, "eps": eps, "K1": K1, "K_r": KR, "rows": rows, "doc": __doc__}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), [float(x) for x in sys.argv[4:]])
