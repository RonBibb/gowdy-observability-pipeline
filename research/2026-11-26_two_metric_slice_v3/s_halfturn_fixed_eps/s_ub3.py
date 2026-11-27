"""Route S, wave D: the final positivity test of the augmented order-3 (RI) from a dumped interval Gamma (s_ri3b.py with
S_RI3_DUMP), with a choice of mu. Rigorous given the dumped enclosures (mid +- rad, rad an outward upper bound):
  Gamma <= Gu := D^{-1}(mid_s + diag(row sums of rad_s))D^{-1}  (scaled by D = diag(mid Gamma)^{1/2}, Gershgorin form),
  Lambda = Lambda_m + dL with |dL_ij| <= Lr_ij (Hermitian), so dL >= -diag(row sums of Lr) =: -D_L, and
  Gu^{-1} + Lambda >= Gu^{-1} + Lambda_m - D_L; positivity of H = Gu + Gu (Lambda_m - D_L) Gu, a point matrix product,
  is decided by an interval LDL* after a congruence by diag(H)^{-1/2}, with the a priori float error bound
  |fl(AB) - AB| <= 2 gamma_{n+2} |A||B| for each product.
usage: python -B s_ub3.py OUT.json DUMP.npz K_r mu [mu ...]   (K_r: augmentation on the even coordinates |k| <= K_r)
"""
import json
import sys

import numpy as np

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
from s_ri_ldl import ldl_pivots  # noqa: E402
from mpmath import iv, mpf  # noqa: E402

lo, hi = HB.lo, HB.hi
U = 2.0 ** -53


def gam(n):
    g = (n + 2) * U
    return g / (1 - g)


def up(x):
    return float(hi(iv.mpf(float(x))))


def main(out, dump, KR, mus):
    d = np.load(dump)
    n, eps = int(d["n"]), float(d["eps"])
    eps_s = "3e-4" if abs(eps - 3e-4) < 1e-12 else "1e-4"
    TINY = 2.0 ** -1022
    for key in ("Gmr", "Gmi", "Grr", "Gri", "Fmr", "Fmi", "Frr", "Fri"):
        a_ = np.abs(d[key])
        assert np.all(np.isfinite(a_)), key
        assert not np.any((a_ > 0) & (a_ < TINY)), key + ": subnormal value in the dump"
        assert np.all(a_ < 1e300), key
    widen = lambda r: r * (1 + 4 * U) + 2.0 ** -1060
    m2 = 2 * n
    Gm = d["Gmr"] + 1j * d["Gmi"]
    Gr = widen(d["Grr"]) + widen(d["Gri"])           # |dGamma_ij| <= rad_re + rad_im
    for i in range(m2):
        Gm[i, i] = Gm[i, i].real
    dg = np.sqrt(Gm.diagonal().real)               # D (point values)
    Ds = 1 / dg
    # scaled mid and radius, with rigorous rounding: inflate the scaled radius by the rounding of the scaling
    Gs = Gm * Ds[:, None] * Ds[None, :]
    Grs = (Gr * Ds[:, None] * Ds[None, :]) * (1 + 8 * U) + 4 * U * np.abs(Gs)
    rsum = Grs.sum(axis=1) * (1 + m2 * U * 2)
    Gu = (Gs + Gs.conj().T) / 2
    Gu = Gu + np.diag(rsum + 4 * U * np.abs(np.diag(Gu)))
    K1 = int(d["K1"])
    ks = list(range(-(K1 - 2), K1 - 1, 2))
    aug = np.array([abs(k) <= KR for k in ks for _ in ("g", "h")])
    assert len(aug) == n
    rows = []
    for mu in mus:
        Fm = d["Fmr"] + 1j * d["Fmi"]
        Fr = widen(d["Frr"]) + widen(d["Fri"])
        # the augmentation (mu eps^2)^2 with the exact decimal eps, rounded up (a larger subtraction is a stronger test),
        # and an error allowance proportional to the operands, not to the (possibly cancelling) difference
        mu2 = float(hi((iv.mpf(mu) * iv.mpf(eps_s) ** 2) ** 2))
        Lm = np.zeros((m2, m2), complex)
        Lr = np.zeros((m2, m2))
        Lm[:n, :n] = Fm - np.diag(np.where(aug, mu2, 0.0))
        Lr[:n, :n] = Fr + 4 * U * np.abs(Lm[:n, :n]) + np.diag(np.where(aug, 2 * U * (np.abs(Fm.diagonal()) + mu2), 0.0))
        for i in range(n):
            Lm[i, n + i] = Lm[n + i, i] = 1.0
        # scaled Lambda: dg_i dg_j Lambda_ij (Lambda_u = D^{-1}... with Gu in scaled units: Lambda_s = D Lambda D)
        Ls = Lm * dg[:, None] * dg[None, :]
        Lrs = Lr * dg[:, None] * dg[None, :] * (1 + 8 * U) + 4 * U * np.abs(Ls)
        DL = Lrs.sum(axis=1) * (1 + m2 * U * 2)
        DL = DL + 4 * U * (np.abs(Ls.diagonal()) + DL)          # so that fl(Ls_ii - DL_i) <= the exact difference
        Le = (Ls + Ls.conj().T) / 2 - np.diag(DL)
        T = Gu @ Le
        H = Gu + T @ Gu
        H = (H + H.conj().T) / 2
        cg = 2 * gam(m2)
        Eb = cg * (np.abs(Gu) @ np.abs(Le) @ np.abs(Gu) + np.abs(T) @ np.abs(Gu)) + 8 * U * np.abs(H)
        Eb = np.maximum(Eb, Eb.T) * 1.01 + 1e-300
        dh = 1 / np.sqrt(np.abs(H.diagonal().real))
        Hs = H * dh[:, None] * dh[None, :]
        Es = Eb * dh[:, None] * dh[None, :] * 1.01 + 8 * U * np.abs(Hs)
        Hiv = [[None] * m2 for _ in range(m2)]
        for i in range(m2):
            for j in range(m2):
                eb = iv.mpf(float(Es[i, j]))
                xr = iv.mpf(float(Hs[i, j].real))
                re_iv = iv.mpf([lo(xr - eb), hi(xr + eb)])
                if i == j:
                    im_iv = iv.mpf(0)
                else:
                    xi_ = iv.mpf(float(Hs[i, j].imag))
                    im_iv = iv.mpf([lo(xi_ - eb), hi(xi_ + eb)])
                Hiv[i][j] = (re_iv, im_iv)
        piv, ok = ldl_pivots(Hiv, list(range(m2)))
        r = {"mu_over_eps2": mu, "K_r": KR, "s_over_eps2": float(d["s"]), "ub_ldl_certified_pd": ok, "ldl_pivot_lower_min": min(float(mpf(p.a)) for p in piv),
             "ldl_npivots": len(piv), "eig_min_scaled_H_float": float(np.linalg.eigvalsh(Hs)[0]), "shift_mean": float(rsum.mean()),
             "shift_max": float(rsum.max()), "D_Lambda_max": float(DL.max()), "D_Lambda_mean": float(DL.mean()), "Es_max": float(Es.max()), "mu2_used_upper": mu2}
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump({"dump": dump, "eps": eps, "K1": K1, "K_r": KR, "rows": rows, "doc": __doc__}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), [float(x) for x in sys.argv[4:]])
