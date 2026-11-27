"""Route 6B: real cos/sin basis and reflection sectors for the expanded configuration-D map.

The background is invariant under sigma: (P, Q)(th) -> (P, -Q)(-th); so is the linearized problem. In the orthonormal real
bases {1, sqrt2 cos k th, sqrt2 sin k th} (inputs and every output channel) R is real and splits into
  sector E (sigma-even): inputs P cos (k >= 0), Q sin (k >= 1);  sector O (sigma-odd): inputs P sin (k >= 1), Q cos (k >= 0).
The momentum constraint (mean of dlambda_theta(a)) only acts on sector O. The change of basis is unitary, so the singular
values equal those of the complex Fourier-basis matrix of route 3-4 (checked in r6b_analyze.py).
"""
import math

import numpy as np
import scipy.sparse as sp

R2 = math.sqrt(0.5)


def in_basis(K, kmax=None):
    """Columns: real input basis vectors as complex vectors in the layout P_{-K..K}, Q_{-K..K}; restricted to |k|<=kmax."""
    kmax = K if kmax is None else kmax
    cols, labels = [], []
    n = 2 * (2 * K + 1)
    for sector in ("E", "O"):
        for ch in (0, 1):
            off = 0 if ch == 0 else 2 * K + 1
            kind = ("cos" if ch == 0 else "sin") if sector == "E" else ("sin" if ch == 0 else "cos")
            for k in range(0 if kind == "cos" else 1, kmax + 1):
                v = np.zeros(n, dtype=complex)
                if k == 0:
                    v[off + K] = 1.0
                elif kind == "cos":
                    v[off + K + k] = R2
                    v[off + K - k] = R2
                else:
                    v[off + K + k] = -1j * R2
                    v[off + K - k] = 1j * R2
                cols.append(v)
                labels.append((sector, "PQ"[ch], kind, k))
    return np.array(cols).T, labels


def out_basis(M):
    """Rows of U_out^H: real coefficients of each output channel block (OP, OQ, Rc: modes -M..M; Lc; Ra: -M..M)."""
    nm = 2 * M + 1
    nrow = 4 * nm + 1
    rows, labels = [], []
    blocks = [("OP", 0), ("OQ", nm), ("Rc", 2 * nm), ("Ra", 3 * nm + 1)]
    for name, off in blocks:
        for kind in ("cos", "sin"):
            for m in range(0 if kind == "cos" else 1, M + 1):
                r = np.zeros(nrow, dtype=complex)
                if m == 0:
                    r[off + M] = 1.0
                elif kind == "cos":
                    r[off + M + m] = R2
                    r[off + M - m] = R2
                else:
                    r[off + M + m] = 1j * R2      # conj of (-i/sqrt2) at +m
                    r[off + M - m] = -1j * R2
                rows.append(r)
                labels.append((name, kind, m))
    r = np.zeros(nrow, dtype=complex)
    r[3 * nm] = 1.0
    rows.append(r)
    labels.append(("Lc", "mean", 0))
    return np.array(rows), labels


def to_real(R, K, M):
    Uin, lin = in_basis(K)
    Uout, lout = out_basis(M)
    Uin_s, Uout_s = sp.csr_matrix(Uin), sp.csr_matrix(Uout)
    out = []
    for Rj in R:
        X = (Uout_s @ sp.csr_matrix(Rj) @ Uin_s).toarray()
        im = float(np.max(np.abs(X.imag)))
        out.append((X.real, im))
    return [x for x, _ in out], [im for _, im in out], lin, lout
