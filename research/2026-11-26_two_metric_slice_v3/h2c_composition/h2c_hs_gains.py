"""Route H2C: finite-band numerical lower bounds for the configuration-D constants C_s (numerically observed).

Uses route M2's observation code unchanged (m2_tangent.M2Tangent: velocity basis = frame Fourier modes |k| <= K,
DOP853 rtol 1e-12, readings by FFT on an n-point grid). For s = 0..3 the readings are weighted as in C_s,
    ||V(c)||_{H^{s+1}}  (rows OP, OQ times <k>^s; M2 already applies <k>),
    ||dlambda_th(c)||_{H^s}, ||dlambda_th(a)||_{H^s}  (rows Rc, Ra times <k>^s),
the lambda mean channel (Lc) is dropped, the inputs are normalized in H^s, and the admissible subspace is the
momentum constraint (M2's defect functional, rescaled to the H^s coordinates). With sigma_s the smallest singular value
(root-sum-square of the three reading norms per unit ||f||_{H^s}), every valid C_s satisfies
    C_s >= 1 / (sqrt(3) sigma_s),
because the sum of the three norms is at most sqrt(3) times their root-sum-square. Finite band only.

usage: python -B h2c_hs_gains.py M2_DIR EPS LAM K n DELAY OUT_JSON [A]     (DELAY: pi/2, pi/4 or a number)
With the optional last argument A: configuration A channels (OP, OQ, Rc), no momentum restriction and sqrt(2) in
place of sqrt(3) (route 1's gain_levels.py convention; control against route 1's 1.734, 1.747, 1.921 eps at the
quarter turn, lam = 0, modes <= 12).
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
from m2_tangent import M2Tangent  # noqa: E402

A0 = 2.0


def main(eps, lam, K, n, d, out, conf="D"):
    t0 = time.time()
    prob = M2Tangent(eps, lam * eps, K, n)
    (c, y), = list(prob.integrate([A0 + d]))
    rows, tail = prob.observe(c, y)
    kin = np.array([k for _, k in prob.labels], dtype=float)
    kout = prob.kU.astype(float)
    wout = np.sqrt(1.0 + kout ** 2)
    win = np.sqrt(1.0 + kin ** 2)
    cvec = np.conj(prob.defect)
    rec = dict(eps=eps, lam=lam, eta=lam * eps, K=K, n=n, d=d, c=c, readings_tail=tail, levels=[])
    # control: M2's own s = 0 configuration-D gain (all five channels, L^2 inputs) must be reproduced
    A0m = prob.matrix(rows, "D")
    _, sv0, _ = np.linalg.svd(A0m @ prob.null_basis(), full_matrices=False)
    rec["control_M2_D_gain_over_eps"] = float(sv0[-1] / eps)
    chans = ("OP", "OQ", "Rc", "Ra") if conf == "D" else ("OP", "OQ", "Rc")
    nch = 3 if conf == "D" else 2
    rec["config"] = conf
    for s in range(4):
        blocks = [(rows[ch] * (wout ** s)[None, :]).T for ch in chans]
        A = np.concatenate(blocks, axis=0) / (win ** s)[None, :]
        if conf == "D":
            cs = cvec / win ** s
            Qm, _ = np.linalg.qr(np.concatenate([cs[:, None] / np.linalg.norm(cs), np.eye(prob.m)], axis=1))
            N = Qm[:, 1:prob.m]
        else:
            N = np.eye(prob.m)
        _, sv, Vh = np.linalg.svd(A @ N, full_matrices=False)
        x = N @ Vh[-1].conj()
        wx = np.abs(x) ** 2
        wx /= wx.sum()
        hi = float(sum(wx[i] for i, (_, k) in enumerate(prob.labels) if abs(k) > K // 2))
        kpk = int(prob.labels[int(np.argmax(wx))][1])
        sig = float(sv[-1])
        rec["levels"].append(dict(s=s, sigma_min=sig, sigma_min_over_eps=sig / eps, next=[float(v) for v in sv[-4:-1][::-1]],
                                  C_s_lower_numerical=1.0 / (math.sqrt(nch) * sig), mass_above_K_over_2=hi,
                                  peak_input_mode=kpk))
        print(json.dumps(rec["levels"][-1]), flush=True)
    C = [L["C_s_lower_numerical"] for L in rec["levels"]]
    rec["C3_over_C0_numerical"] = C[3] / C[0]
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    dspec = a[6]
    d = {"pi/2": math.pi / 2, "pi/4": math.pi / 4}.get(dspec)
    d = float(dspec) if d is None else d
    main(float(a[2]), float(a[3]), int(a[4]), int(a[5]), d, a[7], a[8] if len(a) > 8 else "D")
