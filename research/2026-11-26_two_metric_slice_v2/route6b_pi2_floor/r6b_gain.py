"""Route 6B: gains of the expanded configuration-D map R0 + eps R1 + eps^2 R2 on the admissible subspace.

Rows: OP, OQ, Rc (modes -M..M), Lc, Ra (-M..M); columns: P modes -K..K then Q modes -K..K (unit frame velocities).
Momentum constraint: k = 0 coefficient of Ra(eps) = 0 (same convention as route 3-4: complement of conj(defect)).
"""
import numpy as np


def load(path):
    z = np.load(path)
    return [z["R0"], z["R1"], z["R2"]], int(z["K"]), int(z["M"])


def rows_index(M):
    nm = 2 * M + 1
    return {"OP": slice(0, nm), "OQ": slice(nm, 2 * nm), "Rc": slice(2 * nm, 3 * nm), "Lc": slice(3 * nm, 3 * nm + 1),
            "Ra": slice(3 * nm + 1, 4 * nm + 1), "Ra0": 3 * nm + 1 + M}


def Rof(R, eps, order=2):
    out = R[0].copy()
    if order >= 1:
        out = out + eps * R[1]
    if order >= 2:
        out = out + eps ** 2 * R[2]
    return out


def null_basis(defect):
    if np.linalg.norm(defect) < 1e-300:
        return None
    cvec = np.conj(defect)
    m = len(cvec)
    Qm, _ = np.linalg.qr(np.concatenate([cvec[:, None] / np.linalg.norm(cvec), np.eye(m)], axis=1))
    return Qm[:, 1:m]


def gains(R, M, eps, order=2, count=4, cols=None, want_vector=False):
    A = Rof(R, eps, order)
    if cols is not None:
        A = A[:, cols]
    ix = rows_index(M)
    N = null_basis(A[ix["Ra0"], :])
    Mx = A @ N if N is not None else A
    if want_vector:
        _, s, Vh = np.linalg.svd(Mx, full_matrices=False)
        v = Vh[-1].conj()
        x = N @ v if N is not None else v
        return s[::-1][:count], x
    s = np.linalg.svd(Mx, compute_uv=False)
    return s[::-1][:count], None
