"""Route C1W: symbolic check that the rescaled linearized (Jacobi) equation used for the linear constants C_s
(route 1 z_residual.py docstring, prop:ernst-node-metrics; route 2 DERIVATION_two_ended.md section 8)
    Z_tt - Z_thth + 2 w_t J Z_t - 2 w_th J Z_th + M0 Z = 0,
    M0 = I/(4t^2) + (d_t w_t - d_th w_th) J - (w_t^2 - w_th^2) I - (|U_t|^2 I - U_t U_t^T) + (|U_th|^2 I - U_th U_th^T),
    J = [[0, -1], [1, 0]], w_t = e^P Q_t, w_th = e^P Q_th, U_t = (P_t, e^P Q_t), U_th = (P_th, e^P Q_th) (frame),
is satisfied identically by Z = sqrt(t/c) (dP, e^P dQ) whenever (P, Q) solves the Gowdy equations (G) and (dP, dQ)
solves the linearization of (G). Then the derivative of Theorem 4 (unique) is the map whose lower bound 1/C_s the
linear certificates compute. Also checks the on-shell identity d_t w_t - d_th w_th = (X(1 - V) + W Y)/t^2.
Usage: python -B c1w_jacobi_check.py > out/c1w_jacobi_check.json
"""
import json
import time

import sympy as sp

t0 = time.time()
t, th, c = sp.symbols("t theta c", positive=True)
P = sp.Function("P")(t, th)
Q = sp.Function("Q")(t, th)
p = sp.Function("p")(t, th)     # dP
q = sp.Function("q")(t, th)     # dQ
Pt, Pth, Qt, Qth = P.diff(t), P.diff(th), Q.diff(t), Q.diff(th)
Ptt_sol = -Pt / t + P.diff(th, 2) + sp.exp(2 * P) * (Qt ** 2 - Qth ** 2)
Qtt_sol = -Qt / t + Q.diff(th, 2) - 2 * (Pt * Qt - Pth * Qth)
# linearization of (G) along (p, q)
eps = sp.Symbol("e")
Pe, Qe = P + eps * p, Q + eps * q
GPe = Pe.diff(t, 2) + Pe.diff(t) / t - Pe.diff(th, 2) - sp.exp(2 * Pe) * (Qe.diff(t) ** 2 - Qe.diff(th) ** 2)
GQe = Qe.diff(t, 2) + Qe.diff(t) / t - Qe.diff(th, 2) + 2 * (Pe.diff(t) * Qe.diff(t) - Pe.diff(th) * Qe.diff(th))
LP = sp.expand(sp.diff(GPe, eps).subs(eps, 0))
LQ = sp.expand(sp.diff(GQe, eps).subs(eps, 0))
ptt_sol = sp.solve(LP, p.diff(t, 2))[0]
qtt_sol = sp.solve(LQ, q.diff(t, 2))[0]


def on_shell(expr):
    expr = sp.expand(expr)
    for _ in range(2):
        expr = expr.subs({p.diff(t, 2): ptt_sol, q.diff(t, 2): qtt_sol})
        expr = expr.subs({P.diff(t, 2): Ptt_sol, Q.diff(t, 2): Qtt_sol})
        expr = sp.expand(expr)
    return sp.simplify(expr)


J = sp.Matrix([[0, -1], [1, 0]])
I2 = sp.eye(2)
wt = sp.exp(P) * Qt
wth = sp.exp(P) * Qth
Ut = sp.Matrix([Pt, sp.exp(P) * Qt])
Uth = sp.Matrix([Pth, sp.exp(P) * Qth])
Zv = sp.sqrt(t / c) * sp.Matrix([p, sp.exp(P) * q])
M0 = (I2 / (4 * t ** 2) + (wt.diff(t) - wth.diff(th)) * J - (wt ** 2 - wth ** 2) * I2
      - ((Ut.T * Ut)[0] * I2 - Ut * Ut.T) + ((Uth.T * Uth)[0] * I2 - Uth * Uth.T))
R = Zv.diff(t, 2) - Zv.diff(th, 2) + 2 * wt * J * Zv.diff(t) - 2 * wth * J * Zv.diff(th) + M0 * Zv
res = [on_shell(R[i] / sp.sqrt(t / c)) for i in range(2)]
# discrimination control: flip the sign of the curvature terms (as route 1's z_residual.py does)
M0f = (I2 / (4 * t ** 2) + (wt.diff(t) - wth.diff(th)) * J - (wt ** 2 - wth ** 2) * I2
       + ((Ut.T * Ut)[0] * I2 - Ut * Ut.T) - ((Uth.T * Uth)[0] * I2 - Uth * Uth.T))
Rf = Zv.diff(t, 2) - Zv.diff(th, 2) + 2 * wt * J * Zv.diff(t) - 2 * wth * J * Zv.diff(th) + M0f * Zv
resf = [on_shell(Rf[i] / sp.sqrt(t / c)) for i in range(2)]
# on-shell identity for d_t w_t - d_th w_th in tail variables
V, W, X, Y = -t * Pt, t * Pth, -t * sp.exp(P) * Qt, t * sp.exp(P) * Qth
ident = on_shell(wt.diff(t) - wth.diff(th) - (X * (1 - V) + W * Y) / t ** 2)
out = {"jacobi_residual": [str(r) for r in res], "jacobi_pass": all(r == 0 for r in res),
       "curvature_sign_flipped_residual_nonzero": any(r != 0 for r in resf),
       "omega_identity_residual": str(ident), "omega_identity_pass": ident == 0,
       "sympy": sp.__version__, "wall_seconds": time.time() - t0}
print(json.dumps(out, indent=1))
