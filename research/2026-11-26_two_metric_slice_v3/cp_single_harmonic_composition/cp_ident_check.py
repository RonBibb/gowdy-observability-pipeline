"""Route CP: symbolic check of the identifications in Codex's commutator note (sympy; exact identities).

Checks, with background fields P(t,th), Q(t,th) and perturbations p, q (all symbolic functions):
  I1  the linearized Riemann system of C1_STEP (R) about a background equals d_t y + Lam d_th y = (M/t) y with the
      matrix M used in cp_commutator.py (th-independent part M0 plus the 2Q(Z_bg, .) part), for y = (da+, da-, db+, db-);
  I2  the position rows: dP_t = -dV/t, dQ_t = -e^{-P}(dX - X dP)/t;
  I3  terminal rows: D dP = dW/t, D(e^P dQ) = dY/t + e^P P_th dQ - e^P Q_th dP, and
      dlambda_th = (2/t)(W dV + V dW + Y dX + X dY), as functions of (da+-, db+-, dP, dQ);
  I4  initial row at fixed position (dP = dQ = 0): dlambda_th(a) = -2 (W_a h_1 + Y_a h_2), h = (dP_t, e^P dQ_t).
Prints PASS/FAIL per identity; the S1 identity of C1_STEP (R holds on (G)) is taken from C1_STEP out/c1w_checks.json.

usage: python -B cp_ident_check.py > out/ident_check.json
"""
import json

import sympy as sp

t, th, s = sp.symbols("t theta s", real=True)
P = sp.Function("P")(t, th)
Q = sp.Function("Q")(t, th)
p = sp.Function("p")(t, th)
q = sp.Function("q")(t, th)


def fields(PP, QQ):
    V = -t * sp.diff(PP, t)
    W = t * sp.diff(PP, th)
    X = -t * sp.exp(PP) * sp.diff(QQ, t)
    Y = t * sp.exp(PP) * sp.diff(QQ, th)
    return V, W, X, Y


V, W, X, Y = fields(P, Q)
Vs, Ws, Xs, Ys = fields(P + s * p, Q + s * q)
lin = lambda e: sp.simplify(sp.diff(e, s).subs(s, 0))
dV, dW, dX, dY = (lin(e) for e in (Vs, Ws, Xs, Ys))
res = {}

# I3 terminal rows
res["I3_DdP_eq_dW_over_t"] = sp.simplify(sp.diff(p, th) - dW / t) == 0
lhs = sp.diff(sp.exp(P) * q, th)
rhs = dY / t + sp.exp(P) * sp.diff(P, th) * q - sp.exp(P) * sp.diff(Q, th) * p
res["I3_D_ePdQ"] = sp.simplify(lhs - rhs) == 0
lam_th = 2 * (V * W + X * Y) / t
lam_th_s = 2 * (Vs * Ws + Xs * Ys) / t
dlam = lin(lam_th_s)
res["I3_dlambda_th"] = sp.simplify(dlam - (2 / t) * (W * dV + V * dW + Y * dX + X * dY)) == 0
# lambda_th = -2t <U_t, U_th> in the frame (C1_STEP Proposition 1(c))
res["I3_lambda_th_frame"] = sp.simplify(lam_th + 2 * t * (sp.diff(P, t) * sp.diff(P, th)
                                                         + sp.exp(2 * P) * sp.diff(Q, t) * sp.diff(Q, th))) == 0

# I2 position rows: P_t = -V/t, Q_t = -e^{-P} X / t, linearized
res["I2_dP_t"] = sp.simplify(sp.diff(p, t) - (-dV / t)) == 0
res["I2_dQ_t"] = sp.simplify(sp.diff(q, t) - (-sp.exp(-P) * (dX - X * p) / t)) == 0

# I1 linearized Riemann system: (R) a+_t + a+_th = (W - b+ b-)/t etc. with a+- = (V - 1/2) +- W, b+- = X +- Y.
ap, am, bp, bm = sp.symbols("ap am bp bm")
dap, dam, dbp, dbm = sp.symbols("dap dam dbp dbm")
Rhs = [((ap - am) / 2 - bp * bm), (-(ap - am) / 2 - bp * bm), (bp / 2 + ap * bm), (bm / 2 + am * bp)]
Jac = sp.Matrix([[sp.diff(r, x) for x in (ap, am, bp, bm)] for r in Rhs])
v_, W_, X_, Y_ = sp.symbols("v W X Y")       # v = V - 1/2
subs = {ap: v_ + W_, am: v_ - W_, bp: X_ + Y_, bm: X_ - Y_}
Jb = sp.simplify(Jac.subs(subs))
M_used = sp.Matrix([
    [sp.Rational(1, 2), -sp.Rational(1, 2), -X_ + Y_, -X_ - Y_],
    [-sp.Rational(1, 2), sp.Rational(1, 2), -X_ + Y_, -X_ - Y_],
    [X_ - Y_, 0, sp.Rational(1, 2), v_ + W_],
    [0, X_ + Y_, v_ - W_, sp.Rational(1, 2)]])
res["I1_riemann_jacobian"] = sp.simplify(Jb - M_used) == sp.zeros(4, 4)
res["I1_jacobian"] = str(Jb.tolist())

# I4 initial row at fixed position: dW = dY = 0 at t = a, dP = dQ = 0, h1 = dP_t, h2 = e^P dQ_t
a = sp.symbols("a", positive=True)
h1, h2, Wa, Ya, Pa = sp.symbols("h1 h2 W_a Y_a P_a")
dV_a = -a * h1
dX_a = -a * h2                       # dX = -t e^P (dQ_t + Q_t dP) with dP = 0
Va, Xa = sp.symbols("V_a X_a")
dlam_a = (2 / a) * (Wa * dV_a + Va * 0 + Ya * dX_a + Xa * 0)
res["I4_initial_row"] = sp.simplify(dlam_a - (-2 * (Wa * h1 + Ya * h2))) == 0
print(json.dumps({k: (bool(v) if isinstance(v, (bool, sp.logic.boolalg.BooleanAtom)) else v) for k, v in res.items()},
                 indent=1))
