"""Route CP: finite-band falsification test of the certified A_j (numerically observed).

With M2's observation code unchanged (lam = 0, d = pi/2), the readings of each input mode e^{ik th} (k <= K) are taken
as Fourier coefficients of dP(c), e^{P(c)} dQ(c), dlambda_th(c), dlambda_th(a). The commutator defect
Def_j h = D^j(R h) - R(D^j h) is formed in coefficient space (D = multiplication by i m on outputs, i k on inputs), and
measured in the stacked L^2 norm: the H^1 norm for the two position readings, L^2 for the two lambda readings.
sup ||Def_j h|| / ||h||_{H^{j-1}} on the band must not exceed the certified A_j (out/commutator.json).

usage: python -B cp_defect_check.py M2_DIR EPS K n > out/defect_check_e<EPS>.json
"""
import json
import math
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from m2_tangent import M2Tangent  # noqa: E402


def main(eps, K, n):
    prob = M2Tangent(eps, 0.0, K, n)
    (c, y), = list(prob.integrate([2.0 + math.pi / 2]))
    rows, _ = prob.observe(c, y)
    m = prob.kU.astype(float)
    wm = np.sqrt(1.0 + m ** 2)
    kin = np.array([k for _, k in prob.labels], dtype=float)
    win = np.sqrt(1.0 + kin ** 2)
    # coefficient matrices (outputs x inputs): positions without the <m> weight, lambda rows as they are
    Pp = (rows["OP"] / wm[None, :]).T
    Pq = (rows["OQ"] / wm[None, :]).T
    Lc = rows["Rc"].T
    La = rows["Ra"].T
    Dout = np.diag(1j * m)
    Din = np.diag(1j * kin)
    out = dict(eps=eps, K=K, n=n, levels=[])
    for j in (1, 2, 3):
        Dj_out = np.linalg.matrix_power(Dout, j)
        Dj_in = np.linalg.matrix_power(Din, j)
        blocks = []
        for Mx, wpos in ((Pp, True), (Pq, True), (Lc, False), (La, False)):
            Def = Dj_out @ Mx - Mx @ Dj_in
            if wpos:
                Def = wm[:, None] * Def            # H^1 norm of the position reading
            blocks.append(Def)
        Dfull = np.concatenate(blocks, axis=0) / (win ** (j - 1))[None, :]
        sv = np.linalg.svd(Dfull, compute_uv=False)
        out["levels"].append(dict(j=j, sup_ratio=float(sv[0]), sup_ratio_over_eps=float(sv[0] / eps)))
        print(json.dumps(out["levels"][-1]), file=sys.stderr, flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv
    main(float(a[2]), int(a[3]), int(a[4]))
