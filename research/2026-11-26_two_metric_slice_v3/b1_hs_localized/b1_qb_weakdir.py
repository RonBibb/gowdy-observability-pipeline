"""Route QB (wave C): the weak direction of the low-band block D of Lemma S at the frozen point (float; same section as
wave B: N = 640, K0 = 256, leading tangent, d = pi/2). Reports the right singular vector of D for sigma_D at s = 3 as a
normal velocity gamma_P (Fourier profile) and the T-level weak direction. Numerically observed (a diagnostic).
usage: python -B b1_qb_weakdir.py OUT_JSON
"""
import json
import math
import sys
import time

import numpy as np

import b1_tlevel as TL

t0 = time.time()
out = sys.argv[1]
TL.QUOTIENT = False
eps, lam, d, N, K0, s = 1e-4, 0.03, math.pi / 2, 640, 256, 3
B = TL.build(eps, lam, d, N)
kin, kmid, kout = B["kin"], B["kmid"], B["kout"]
T = np.concatenate([B["pos1"], B["pos2"], B["vel"]], axis=0)
kO = np.concatenate([kmid, kmid, kout]).astype(float)
kI = kin.astype(float)
Qt, Rt = np.linalg.qr(T)
Pm = np.abs(kin) <= K0
W = (1.0 + kI ** 2) ** (s / 2)
blocks = []
for i in range(s + 1):
    Ei = math.sqrt(math.comb(s, i)) * (((1j * kO) ** i)[:, None] * T - T * ((1j * kI) ** i)[None, :])
    Li = np.linalg.solve(Rt, Qt.conj().T @ Ei[:, Pm])
    blocks.append(math.sqrt(math.comb(s, i)) * np.diag((1j * kI[Pm]) ** i) + Li[Pm, :])
Dm = np.concatenate(blocks, axis=0) / W[Pm][None, :]
U, S, Vh = np.linalg.svd(Dm, full_matrices=False)
v = Vh[-1].conj()                          # coefficients of B gamma_P / ||.||, i.e. <l>^3 gamma_l
gam = v / W[Pm]
kP = kin[Pm]
mass = np.abs(v) ** 2
mass /= mass.sum()
order = np.argsort(-mass)[:10]
prof = {int(abs(kP[i])): 0.0 for i in order}
for i in range(len(kP)):
    if int(abs(kP[i])) in prof:
        prof[int(abs(kP[i]))] += float(mass[i])
rec = dict(point="lam = 3/100, eps = 1e-4, d = pi/2", s=s, K0=K0, N=N, sigma_D=float(S[-1]), next=[float(x) for x in S[-4:-1][::-1]],
           top_modes_by_H3_mass=prof, mass_abs_k_le_8=float(mass[np.abs(kP) <= 8].sum()),
           mass_abs_k_le_16=float(mass[np.abs(kP) <= 16].sum()), mass_abs_k_gt_64=float(mass[np.abs(kP) > 64].sum()),
           parity_even_mass=float(mass[(kP % 2) == 0].sum()), wall_s=time.time() - t0,
           label="numerically observed (float; the same finite section as wave B)")
json.dump(rec, open(out, "w"), indent=1)
print(json.dumps(rec))
