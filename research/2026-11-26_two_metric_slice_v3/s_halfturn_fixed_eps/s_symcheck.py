"""Route S, wave B: check the derived leading high-frequency forms of the first-order readings of even inputs
(complex basis, 6B's exp_K1024_pi2.npz) against the formulas of DERIVATION_S.md section 10.
usage: python -B s_symcheck.py OUT.json k1 k2 ..."""
import json, math, sys
import numpy as np
from scipy.integrate import quad
from scipy.special import j0, y0, j1, y1
SC = "/mnt/linux-research/research-scratch/2026-11-26_gowdy_v2/route6b"
a, d = 2.0, math.pi / 2
c = a + d
z = np.load(f"{SC}/exp_K1024_pi2.npz")
K, M = int(z["K"]), int(z["M"])
nm = 2 * M + 1
R1 = z["R1"]
R0 = z["R0"]
I = quad(lambda s: math.sin(2 * s) / math.sqrt(a + s), 0, math.pi / 2, epsabs=1e-14)[0]
# p1(t): p1'' + p1'/t + p1 = 0, p1(a) = 1, p1'(a) = 0  ->  p1 = (pi a / 2) [Y1(a) J0(t) - J1(a) Y0(t)]
p1 = lambda t: (math.pi * a / 2) * (y1(a) * j0(t) - j1(a) * y0(t))
p1c = p1(c)
ePhc = math.exp(0.2) * math.sqrt(a / c)
br = lambda m: math.sqrt(1 + m * m)
colP = lambda k: k + K
colQ = lambda k: 2 * K + 1 + k + K
rOP = lambda m: m + M
rOQ = lambda m: nm + m + M
rRc = lambda m: 2 * nm + m + M
out = {"I": I, "p1(c)": p1c, "rows": []}
for k in [int(x) for x in sys.argv[2:]]:
    sk = (-1) ** (k // 2)
    for sgn in (1, -1):
        m = k + sgn
        # (i) Q input -> P sideband
        u1 = R1[rOP(m), colQ(k)] / br(m)
        pred_u1 = 1j * sk * math.exp(0.2) * I / (m * math.sqrt(c))
        rc_ratio = R1[rRc(m), colQ(k)] / (1j * m * u1)
        # (ii) Q input -> Q sideband
        w1 = R1[rOQ(m), colQ(k)] / (ePhc * br(m))
        pred_w1 = sgn * sk * math.exp(-0.2) / (2 * m)
        # (iii) P input -> Q sideband
        wt = R1[rOQ(m), colP(k)] / (ePhc * br(m))
        pred_wt = -1j * sk * math.sqrt(a) * I / (2 * m)
        # (iv) P input -> Rc, OP
        rho = R1[rRc(m), colP(k)]
        pred_rho = -sgn * 1j * math.sqrt(a * c) * sk * p1c
        opP = R1[rOP(m), colP(k)]
        # R0 gains at the odd mode m
        uP = R0[rOP(m), colP(m)] / br(m)
        pred_uP = math.sqrt(a / c) * math.sin(m * d) / m
        gQ = R0[rOQ(m), colQ(m)]
        pred_gQ = br(m) * math.sqrt(a / c) * math.sin(m * d) / m
        rec = {"k": k, "m": m, "u1": [u1.real, u1.imag], "u1/pred": complex(u1 / pred_u1).real, "u1/pred_im": complex(u1 / pred_u1).imag,
               "Rc/(i m u1)": abs(rc_ratio), "w1/pred": complex(w1 / pred_w1).real, "w1/pred_im": complex(w1 / pred_w1).imag,
               "wt/pred": complex(wt / pred_wt).real, "wt/pred_im": complex(wt / pred_wt).imag,
               "rho/pred": complex(rho / pred_rho).real, "rho/pred_im": complex(rho / pred_rho).imag, "|OP of P input|": abs(opP),
               "uP/pred": (uP / pred_uP).real, "gQ/pred": (gQ / pred_gQ).real}
        out["rows"].append(rec)
        print(json.dumps({kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "u1"}), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
