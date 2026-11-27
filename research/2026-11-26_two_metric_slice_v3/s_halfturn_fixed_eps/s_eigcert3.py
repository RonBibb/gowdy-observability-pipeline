"""Verified positivity of the augmented order-3 matrix from saved interval data.

The mathematical test is H = Gu + Gu Le Gu > 0, where Gu bounds the
scaled Gram matrix from above and Le bounds the scaled Lambda from below.
Gershgorin shifts are assembled in interval arithmetic. The two diagonal
congruences use one actual floating-point scaling and its interval inverse;
independently rounded reciprocals are not treated as exact inverses.

The final eigendecomposition is only a candidate decomposition. Its
orthogonality defect, residual, and the enclosure penalty are bounded
independently. Frobenius norms sum squares of the actual real and imaginary
binary64 components in interval arithmetic; no rounded complex modulus is
used as an exact upper bound. Penalty sums remain intervals until the
positivity decision and directed JSON conversion.

The dense-product bounds assume ordinary IEEE binary64 arithmetic and the
standard complex-dot-product bound 2 gamma_(n+2) |A||B|. Absolute underflow
allowances are included; non-finite intermediates fail closed. Saved arrays
must enclose the stated Hermitian Gram/F matrices. An extra midpoint/radius
serialization allowance covers the binary64 conversion used by the archived
producer. The analytic operator inequality and the saved quadrature
remainder enclosures remain inputs to this numerical checker.

Usage: python -B s_eigcert3.py OUT.json DUMP.npz K_r mu [mu ...]
"""
import json
import math
import sys

import numpy as np
from mpmath import iv

# This checker needs only NumPy and mpmath. It does not import the archived
# producer merely to reuse helpers, so no host paths or private dependencies
# enter the positivity decision.
iv.dps = 60
U = 2.0 ** -53
ETA = iv.mpf(2) ** -1074


def upper_float(x):
    """Binary64 value above an interval's upper endpoint, including conversion."""
    value = math.nextafter(float(iv.mpf(x).b), math.inf)
    if not math.isfinite(value):
        raise ArithmeticError("non-finite upper bound")
    return value


def lower_float(x):
    """Binary64 value below an interval's lower endpoint, including conversion."""
    value = math.nextafter(float(iv.mpf(x).a), -math.inf)
    if not math.isfinite(value):
        raise ArithmeticError("non-finite lower bound")
    return value


def upper_point(x):
    return iv.mpf(iv.mpf(x).b)


def gamma(n):
    nu = iv.mpf(n) * iv.mpf(U)
    if not nu.b < 1:
        raise ArithmeticError("rounding bound outside its domain")
    return nu / (1 - nu)


def finite(A):
    A = np.asarray(A)
    if not np.all(np.isfinite(A)):
        raise ArithmeticError("non-finite floating-point intermediate")
    return A


def add_up(A, B):
    with np.errstate(over="ignore", invalid="ignore"):
        return finite(np.nextafter(np.asarray(A) + np.asarray(B), math.inf))


def mul_up(A, B):
    with np.errstate(over="ignore", invalid="ignore"):
        return finite(np.nextafter(np.asarray(A) * np.asarray(B), math.inf))


def abs_up(A):
    """A componentwise modulus majorant, using real/imaginary l1 norms.

    Binary64 absolute values of components are exact. The one addition is
    rounded upward explicitly; the l1 majorant avoids assumptions on hypot.
    """
    A = finite(A)
    return add_up(np.abs(A.real), np.abs(A.imag))


def matmul_up(A, B):
    """Upper bound for a nonnegative real matrix product, including underflow."""
    A, B = finite(A), finite(B)
    if np.any(A < 0) or np.any(B < 0):
        raise ValueError("positive product bound received a negative entry")
    n = A.shape[1]
    factor = upper_float(1 / (1 - gamma(n)))
    guard = upper_float(iv.mpf(n + 2) * ETA / (1 - gamma(n)))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        C = finite(A @ B)
    return add_up(mul_up(C, factor), guard)


def frob_up(A):
    """Interval upper endpoint for the norm of the actual binary64 matrix."""
    A = finite(A)
    if A.dtype.kind not in "fc" or A.dtype.itemsize > (16 if A.dtype.kind == "c" else 8):
        raise TypeError("the checker accepts binary64 components only")
    total = iv.mpf(0)
    for value in A.flat:
        re = iv.mpf(float(value.real))
        im = iv.mpf(float(value.imag))
        total += re ** 2 + im ** 2
    return upper_point(iv.sqrt(total))


def _component_interval(mid, radius):
    """Recover an archived component enclosure, guarding its float export.

    The old producer exported a rounded midpoint and a rounded radius about
    its pre-export midpoint. Include that midpoint displacement explicitly,
    rather than relying on unrelated later error-budget slack.
    """
    m, r = iv.mpf(float(mid)), iv.mpf(float(radius))
    if not r.a >= 0:
        raise ValueError("negative saved enclosure radius")
    guard = 2 * iv.mpf(U) * abs(m) / (1 - iv.mpf(U)) + 2 * ETA
    rad = r * (1 + 4 * iv.mpf(U)) + guard
    return m + iv.mpf([-1, 1]) * rad


def _distance_l1(re, im, center):
    return upper_point(abs(re - iv.mpf(float(center.real)))
                       + abs(im - iv.mpf(float(center.imag))))


def build(dump, KR, mu):
    """Re-enclose both congruences and the dense positivity-test matrix."""
    with np.load(dump, allow_pickle=False) as data:
        d = {key: np.array(data[key], copy=True) for key in data.files}
    n, eps = int(d["n"]), float(d["eps"])
    if eps not in (float("3e-4"), float("1e-4")):
        raise ValueError("unsupported amplitude in saved enclosure")
    eps_s = "3e-4" if eps == float("3e-4") else "1e-4"
    mu_iv = iv.mpf(mu)
    if not mu_iv.a > 0 or not isinstance(KR, int) or KR < 0:
        raise ValueError("mu must be positive and K_r a nonnegative integer")
    m = 2 * n
    if n <= 0:
        raise ValueError("saved basis dimension must be positive")
    for key in ("Gmr", "Gmi", "Grr", "Gri", "Fmr", "Fmi", "Frr", "Fri"):
        finite(d[key])
        if d[key].dtype != np.dtype("float64"):
            raise TypeError("saved enclosure components must be binary64: " + key)
        expected = (m, m) if key.startswith("G") else (n, n)
        if d[key].shape != expected:
            raise ValueError("unexpected enclosure shape: " + key)
    Gm = d["Gmr"] + 1j * d["Gmi"]
    if np.any(Gm.diagonal().real <= 0):
        raise ValueError("Gram scaling requires positive midpoint diagonal")
    scale = finite(1 / np.sqrt(Gm.diagonal().real))
    if np.any(scale <= 0):
        raise ValueError("invalid Gram congruence")
    si = [iv.mpf(float(x)) for x in scale]
    inverse = [1 / x for x in si]
    Gcenter = finite(Gm * scale[:, None] * scale[None, :])
    Gcenter = finite((Gcenter + Gcenter.conj().T) / 2)
    grows = [iv.mpf(0) for _ in range(m)]
    for i in range(m):
        for j in range(m):
            re = _component_interval(d["Gmr"][i, j], d["Grr"][i, j]) * si[i] * si[j]
            im = _component_interval(d["Gmi"][i, j], d["Gri"][i, j]) * si[i] * si[j]
            grows[i] += _distance_l1(re, im, Gcenter[i, j])
    Gu = Gcenter.copy()
    for i in range(m):
        Gu[i, i] = upper_float(iv.mpf(float(Gcenter[i, i].real)) + grows[i])

    K1 = int(d["K1"])
    ks = list(range(-(K1 - 2), K1 - 1, 2))
    aug = np.array([abs(k) <= KR for k in ks for _ in ("g", "h")])
    if len(aug) != n:
        raise ValueError("augmentation mask does not match the saved basis")
    augmentation = (mu_iv * iv.mpf(eps_s) ** 2) ** 2
    mu2 = upper_float(augmentation)
    Fm = d["Fmr"] + 1j * d["Fmi"]
    Lm = np.zeros((m, m), complex)
    Lm[:n, :n] = Fm - np.diag(np.where(aug, mu2, 0.0))
    for i in range(n):
        Lm[i, n + i] = Lm[n + i, i] = 1.0
    # This floating inverse is only a center choice. Every discrepancy from
    # the exact inverse of the actual Gram scaling is enclosed below.
    inv_center = finite(1 / scale)
    Lcenter = finite(Lm * inv_center[:, None] * inv_center[None, :])
    Lcenter = finite((Lcenter + Lcenter.conj().T) / 2)
    lrows = [iv.mpf(0) for _ in range(m)]
    for i in range(m):
        for j in range(m):
            if i < n and j < n:
                re = _component_interval(d["Fmr"][i, j], d["Frr"][i, j])
                im = _component_interval(d["Fmi"][i, j], d["Fri"][i, j])
                if i == j and aug[i]:
                    re -= augmentation
            else:
                re = iv.mpf(int((i < n and j == n + i) or (j < n and i == n + j)))
                im = iv.mpf(0)
            re, im = re * inverse[i] * inverse[j], im * inverse[i] * inverse[j]
            lrows[i] += _distance_l1(re, im, Lcenter[i, j])
    Le = Lcenter.copy()
    for i in range(m):
        Le[i, i] = lower_float(iv.mpf(float(Lcenter[i, i].real)) - lrows[i])

    # Bound each dense product before propagating its error. All positive
    # matrix operations below are explicitly upward, replacing the previous
    # informal 1% padding with an auditable error budget.
    Gu, Le = finite(Gu), finite(Le)
    T = finite(Gu @ Le)
    P = finite(T @ Gu)
    Hpre = finite(Gu + P)
    H = finite((Hpre + Hpre.conj().T) / 2)
    cg = upper_float(2 * gamma(m + 2))
    dot_guard = upper_float(16 * iv.mpf(m + 2) * ETA)
    ET = add_up(mul_up(cg, matmul_up(abs_up(Gu), abs_up(Le))), dot_guard)
    EP = add_up(mul_up(cg, matmul_up(abs_up(T), abs_up(Gu))), dot_guard)
    EHpre = add_up(add_up(matmul_up(ET, abs_up(Gu)), EP),
                    add_up(mul_up(U, add_up(abs_up(Gu), abs_up(P))), upper_float(2 * ETA)))
    EH = add_up(mul_up(0.5, add_up(EHpre, EHpre.T)),
                add_up(mul_up(U / 2, add_up(abs_up(Hpre), abs_up(Hpre.T))), upper_float(2 * ETA)))
    if np.any(H.diagonal().real == 0):
        raise ValueError("zero diagonal in the final congruence")
    dh = finite(1 / np.sqrt(np.abs(H.diagonal().real)))
    Hs = finite(H * dh[:, None] * dh[None, :])
    Hs = finite((Hs + Hs.conj().T) / 2)
    di = [iv.mpf(float(x)) for x in dh]
    Es = np.empty((m, m), float)
    for i in range(m):
        for j in range(m):
            fac = di[i] * di[j]
            re = iv.mpf(float(H[i, j].real)) * fac
            im = iv.mpf(float(H[i, j].imag)) * fac
            Es[i, j] = upper_float(iv.mpf(float(EH[i, j])) * fac
                                   + _distance_l1(re, im, Hs[i, j]))
    Es = np.maximum(Es, Es.T)
    return Hs, Es, float(d["s"]), eps, K1


def main(out, dump, KR, mus):
    if not mus:
        raise ValueError("at least one augmentation mu is required")
    rows = []
    for mu in mus:
        Hs, Es, s_, eps, K1 = build(dump, KR, mu)
        m = len(Hs)
        L, V = np.linalg.eigh(Hs)
        finite(L)
        finite(V)
        # These are norms of point matrices, enclosed directly from their
        # binary64 real and imaginary components, not np.abs approximations.
        vnorm, hnorm = frob_up(V), frob_up(Hs)
        cg = 2 * gamma(m + 2)
        underflow = 16 * iv.mpf(m) * (m + 2) * ETA
        VV = finite(V.conj().T @ V)
        F = finite(VV - np.eye(m))
        Fb = (frob_up(F) + cg * vnorm ** 2 + underflow
              + iv.mpf(U) * (frob_up(VV) + iv.sqrt(iv.mpf(m))) + 2 * m * ETA)
        VL = finite(V * L[None, :])
        P = finite(VL @ V.conj().T)
        R = finite(Hs - P)
        lmax = iv.mpf(float(np.max(np.abs(L))))
        vl_error = iv.mpf(U) * vnorm * lmax + 2 * m * ETA
        product_error = cg * frob_up(VL) * vnorm + underflow
        subtraction_error = iv.mpf(U) * (hnorm + frob_up(P)) + 2 * m * ETA
        Rb = frob_up(R) + vl_error * vnorm + product_error + subtraction_error
        # Es is already a modulus bound. Retain the old sqrt(2) envelope as
        # a conservative allowance for the componentwise-box interpretation.
        row_sums = [sum((iv.mpf(float(x)) for x in row), iv.mpf(0)) for row in Es]
        Einf = iv.sqrt(2) * iv.mpf(max(x.b for x in row_sums))
        lmin = iv.mpf(float(L.min()))
        pen_orth = abs(lmin) * Fb
        # Negative candidate eigenvalues also need the orthogonality error:
        # multiplying by 1 + Fb gives a valid lower bound in that branch.
        lb = (lmin * (1 - Fb) if lmin.a > 0 else lmin * (1 + Fb)) - Rb - Einf
        reported_lower = lower_float(lb)
        ok = bool(lmin.a > 0 and Fb.b < 1 and lb.a > 0 and reported_lower > 0)
        row = {"s_over_eps2": s_, "mu_over_eps2": float(mu), "K_r": KR,
               "ub_ldl_certified_pd": ok,
               "certified_by": "interval real/imag norms and directed dense-product enclosures",
               "lambda_min_float_estimate": float(L.min()),
               "orthogonality_defect_upper": upper_float(Fb),
               "orthogonality_penalty_upper": upper_float(pen_orth),
               "residual_penalty_upper": upper_float(Rb),
               "enclosure_penalty_upper": upper_float(Einf),
               "signed_margin_lower": reported_lower}
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    with open(out, "w") as target:
        json.dump({"dump": str(dump), "eps": eps, "K1": K1, "K_r": KR,
                   "rows": rows, "doc": __doc__}, target, indent=1, allow_nan=False)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit(__doc__.split("Usage:", 1)[1].strip())
    # Preserve decimal mu arguments rather than pre-rounding them to binary64.
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:])
