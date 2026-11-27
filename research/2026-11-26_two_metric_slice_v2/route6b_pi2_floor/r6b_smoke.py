import json, math, sys, time
import numpy as np
sys.path.insert(0, ".")
import r6b_expand as X
import r6b_gain as G
K = int(sys.argv[1])
t0 = time.time()
R, meta = X.assemble(K, math.pi / 2, verbose=True)
print("wall", round(time.time() - t0, 1), "nfev", meta["nfev"])
M = meta["M"]
g0 = np.linalg.norm(R[0], axis=0)
print("Q even R0 col norms max:", max(g0[(2*K+1)+k+K] for k in range(-K, K+1) if k % 2 == 0 and k != 0))
for KK in (8, 16, 32, 64):
    if KK > K: break
    cols = np.r_[np.arange(K - KK, K + KK + 1), (2 * K + 1) + np.arange(K - KK, K + KK + 1)]
    g, _ = G.gains(R, M, 1e-7, cols=cols)
    print("K", KK, "gain/eps at eps=1e-7:", g[0] / 1e-7, " P1:", 4 * math.exp(0.2) * math.sin(math.pi / (KK + 2)))
