"""Route C1W: symbolic identity checks behind C1_STEP.md (sympy; no numerics beyond exact algebra).

Checks:
 S1  The four Riemann transport equations used by route 1 and H2C,
       (d_t + d_th) a+ = (W - b+ b-)/t,   (d_t - d_th) a- = (-W - b+ b-)/t,
       (d_t + d_th) b+ = (b+/2 + a+ b-)/t, (d_t - d_th) b- = (b-/2 + a- b+)/t,
     a+- = (V - 1/2) +- W, b+- = X +- Y, V = -t P_t, W = t P_th, X = -t e^P Q_t, Y = t e^P Q_th,
     hold identically modulo the second-order Gowdy equations
       P_tt + P_t/t - P_thth - e^{2P}(Q_t^2 - Q_th^2) = 0,  Q_tt + Q_t/t - Q_thth + 2(P_t Q_t - P_th Q_th) = 0.
 S2  The nonlinearity of S1 is exactly quadratic: N(Z) = (-b+ b-, -b+ b-, a+ b-, a- b+), linear part
     L Z = ((a+ - a-)/2, -(a+ - a-)/2, b+/2, b-/2); its matrix has operator norm 1.
 S3  Propagation of the reconstruction identities: if P_t = -V/t, Q_t = -e^{-P} X/t and (V, W, X, Y) solve the
     first-order system, then E_W = W - t P_th and E_Y = Y - t e^P Q_th obey d_t E_W = E_W/t and
     d_t E_Y = (1 - V) E_Y/t + (terms proportional to E_W). So E_W(a) = E_Y(a) = 0 propagates.
 S4  lambda_th = -2t (P_t P_th + e^{2P} Q_t Q_th) equals 2 (V W + X Y)/t.
 S1c Converse: off shell the V and X residuals equal -t G_P and -t e^P G_Q; the W and Y residuals vanish
     identically, so the first-order system with the definitions of V, W, X, Y is equivalent to the Gowdy equations.
 S5  Bilinear constants: the matrix of componentwise bounds for 2Q(Z_bg, .) has squared norm
     <= 4 beta^2 + 2 alpha^2 (route 1's Lambda_1^2); the bound for 2Q(D, .) is 2 M_s <= sqrt6 M_s (Lambda_2);
     |||N(D)|||^2 <= (M_s^2/2) |||D|||^4 via S^2/2 - (2CD + AD + BC) = (A+B)^2/2 + (C-D)^2/2 + AC + BD.
Usage: python -B c1w_checks.py > out/c1w_checks.json
"""
import json
import platform
import sys
import time

import sympy as sp

t0 = time.time()
t, th = sp.symbols("t theta", positive=True)
P = sp.Function("P")(t, th)
Q = sp.Function("Q")(t, th)
Pt, Pth, Qt, Qth = P.diff(t), P.diff(th), Q.diff(t), Q.diff(th)
Ptt_sol = -Pt / t + P.diff(th, 2) + sp.exp(2 * P) * (Qt ** 2 - Qth ** 2)
Qtt_sol = -Qt / t + Q.diff(th, 2) - 2 * (Pt * Qt - Pth * Qth)


def on_shell(expr):
    expr = sp.expand(expr)
    expr = expr.subs({P.diff(t, 2): Ptt_sol, Q.diff(t, 2): Qtt_sol})
    return sp.simplify(sp.expand(expr))


V = -t * Pt
W = t * Pth
X = -t * sp.exp(P) * Qt
Y = t * sp.exp(P) * Qth
ap, am = (V - sp.Rational(1, 2)) + W, (V - sp.Rational(1, 2)) - W
bp, bm = X + Y, X - Y

res = {}
S1 = {
    "a+": on_shell(ap.diff(t) + ap.diff(th) - (W - bp * bm) / t),
    "a-": on_shell(am.diff(t) - am.diff(th) - (-W - bp * bm) / t),
    "b+": on_shell(bp.diff(t) + bp.diff(th) - (bp / 2 + ap * bm) / t),
    "b-": on_shell(bm.diff(t) - bm.diff(th) - (bm / 2 + am * bp) / t),
}
res["S1_riemann_residuals"] = {k: str(v) for k, v in S1.items()}
res["S1_pass"] = all(v == 0 for v in S1.values())

# S1b: the four tau-form equations of low_velocity_tail.tex (d_tau = -t d_t, e^{-tau} = t)
tau_form = {
    "V": on_shell(-t * V.diff(t) - (t * W.diff(th) + X ** 2 - Y ** 2)),
    "W": on_shell(-t * W.diff(t) - (t * V.diff(th) - W)),
    "X": on_shell(-t * X.diff(t) - (t * Y.diff(th) - V * X + W * Y)),
    "Y": on_shell(-t * Y.diff(t) - (t * X.diff(th) + (V - 1) * Y - W * X)),
}
res["S1b_tau_form_residuals"] = {k: str(v) for k, v in tau_form.items()}
res["S1b_pass"] = all(v == 0 for v in tau_form.values())

# S1c: converse direction. Off shell, the V and X residuals of the first-order system are multiples of the two
# Gowdy residuals, and the W and Y residuals vanish identically (they are the definitions W = t P_th, Y = t e^P Q_th).
GP = P.diff(t, 2) + Pt / t - P.diff(th, 2) - sp.exp(2 * P) * (Qt ** 2 - Qth ** 2)
GQ = Q.diff(t, 2) + Qt / t - Q.diff(th, 2) + 2 * (Pt * Qt - Pth * Qth)
off = {
    "V + t G_P": sp.simplify(sp.expand(V.diff(t) + W.diff(th) + (X ** 2 - Y ** 2) / t + t * GP)),
    "W": sp.simplify(sp.expand(W.diff(t) + V.diff(th) - W / t)),
    "X + t e^P G_Q": sp.simplify(sp.expand(X.diff(t) + Y.diff(th) - (V * X - W * Y) / t + t * sp.exp(P) * GQ)),
    "Y": sp.simplify(sp.expand(Y.diff(t) + X.diff(th) - (Y - V * Y + W * X) / t)),
}
res["S1c_off_shell_residuals"] = {k: str(v) for k, v in off.items()}
res["S1c_pass"] = all(v == 0 for v in off.values())

# S2: quadratic structure and linear-part norm
A1, A2, B1, B2 = sp.symbols("A1 A2 B1 B2")
Z = sp.Matrix([A1, A2, B1, B2])
Wz = (A1 - A2) / 2
rhs = sp.Matrix([Wz - B1 * B2, -Wz - B1 * B2, B1 / 2 + A1 * B2, B2 / 2 + A2 * B1])
Lmat = sp.Matrix(4, 4, lambda i, j: sp.diff(rhs[i], Z[j]).subs({A1: 0, A2: 0, B1: 0, B2: 0}))
Nz = sp.simplify(rhs - Lmat * Z)
third = [sp.diff(Nz[i], Z[j], Z[k], Z[l]) for i in range(4) for j in range(4) for k in range(4) for l in range(4)]
res["S2_linear_matrix"] = str(Lmat.tolist())
res["S2_linear_part_eigenvalues_of_LtL"] = [str(e) for e in (Lmat.T * Lmat).eigenvals().keys()]
res["S2_N"] = str(list(Nz))
res["S2_exactly_quadratic"] = all(sp.simplify(x) == 0 for x in third) and all(
    sp.simplify(Nz[i].subs({A1: 2 * A1, A2: 2 * A2, B1: 2 * B1, B2: 2 * B2}) - 4 * Nz[i]) == 0 for i in range(4))

# S3: propagation of W = t P_th and Y = t e^P Q_th along the first-order system
Pf = sp.Function("p")(t, th)          # reconstructed P
Qf = sp.Function("q")(t, th)          # reconstructed Q
Vf, Wf, Xf, Yf = [sp.Function(n)(t, th) for n in ("v", "w", "x", "y")]
sysrhs = {  # d_t of each first-order unknown, from the tau form
    Vf: -(Wf.diff(th)) - (Xf ** 2 - Yf ** 2) / t,
    Wf: -(Vf.diff(th)) + Wf / t,
    Xf: -(Yf.diff(th)) + (Vf * Xf - Wf * Yf) / t,
    Yf: -(Xf.diff(th)) + (Yf - Vf * Yf + Wf * Xf) / t,
}
recon = {Pf: -Vf / t, Qf: -sp.exp(-Pf) * Xf / t}


def dt_sub(expr):
    d = expr.diff(t)
    reps = {}
    for f, r in list(sysrhs.items()) + list(recon.items()):
        reps[f.diff(t)] = r
        reps[f.diff(t, th)] = r.diff(th)
        reps[f.diff(th, t)] = r.diff(th)
    return sp.expand(d.subs(reps))


EW = Wf - t * Pf.diff(th)
EY = Yf - t * sp.exp(Pf) * Qf.diff(th)
r3w = sp.simplify(dt_sub(EW) - EW / t)
# d_t E_Y - (1 - V) E_Y / t, then remove the E_W dependence by substituting P_th = (W - E_W)/t
EWs = sp.Symbol("E_W")
r3y = sp.simplify(dt_sub(EY) - (1 - Vf) * EY / t)
r3y_EW = sp.simplify(r3y.subs(Pf.diff(th), (Wf - EWs) / t))
res["S3_dEW_minus_EW_over_t"] = str(r3w)
res["S3_dEY_minus_(1-V)EY_over_t"] = str(r3y_EW)
res["S3_pass"] = (r3w == 0) and (sp.simplify(r3y_EW.subs(EWs, 0)) == 0)

# S4: lambda_th in tail variables
res["S4_lambda_th_identity"] = str(sp.simplify(-2 * t * (Pt * Pth + sp.exp(2 * P) * Qt * Qth) - 2 * (V * W + X * Y) / t))
res["S4_pass"] = sp.simplify(-2 * t * (Pt * Pth + sp.exp(2 * P) * Qt * Qth) - 2 * (V * W + X * Y) / t) == 0

# S5: bilinear constants
al, be = sp.symbols("alpha beta", nonnegative=True)
M = sp.Matrix([[0, 0, be, be], [0, 0, be, be], [be, 0, 0, al], [0, be, al, 0]])  # rows: components of 2Q(Zbg, psi)
G = M.T * M
lam = sp.Symbol("lam")
charp = sp.factor((G - lam * sp.eye(4)).det())
# largest root of the symmetric block lam^2 - (5b^2 + a^2) lam + 4 b^4; check (4b^2+2a^2) dominates it:
blk = sp.Matrix([[be ** 2, al * be], [al * be, 4 * be ** 2 + al ** 2]])
tr, dt_ = blk.trace(), blk.det()
# lam_max <= T  <=>  T >= tr/2 and (T - tr/2)^2 >= tr^2/4 - det
T = 4 * be ** 2 + 2 * al ** 2
cond1 = sp.simplify(T - tr / 2)
cond2 = sp.expand((T - tr / 2) ** 2 - (tr ** 2 / 4 - dt_))
res["S5_charpoly_GtG"] = str(charp)
res["S5_Lambda1_cond1 (>=0)"] = str(cond1)
res["S5_Lambda1_cond2 (>=0)"] = str(cond2)
Aq, Bq, Cq, Dq = sp.symbols("A B C D", nonnegative=True)
Sq = Aq + Bq + Cq + Dq
idN = sp.expand(Sq ** 2 / 2 - (2 * Cq * Dq + Aq * Dq + Bq * Cq) - ((Aq + Bq) ** 2 / 2 + (Cq - Dq) ** 2 / 2 + Aq * Cq + Bq * Dq))
res["S5_N_identity_residual"] = str(idN)
res["S5_pass"] = (sp.simplify(cond1 - (sp.Rational(3, 2) * be ** 2 + sp.Rational(3, 2) * al ** 2)) == 0
                  and sp.simplify(cond2 - (2 * al ** 2 * be ** 2 + 2 * al ** 4)) == 0 and idN == 0)
res["S5_note"] = ("cond1 = 3(a^2+b^2)/2 >= 0 and cond2 = 2a^2b^2 + 2a^4 >= 0, so the largest eigenvalue of the "
                  "symmetric block (the only block that can exceed a^2 + b^2) is <= 4b^2 + 2a^2; the antisymmetric "
                  "block has eigenvalues 0 and a^2 + b^2 <= 4b^2 + 2a^2.")
res["all_pass"] = all(res[k] for k in ("S1_pass", "S1b_pass", "S1c_pass", "S2_exactly_quadratic", "S3_pass", "S4_pass", "S5_pass"))
res["meta"] = {"sympy": sp.__version__, "python": sys.version.split()[0], "platform": platform.platform(),
               "wall_seconds": time.time() - t0}
print(json.dumps(res, indent=1))
