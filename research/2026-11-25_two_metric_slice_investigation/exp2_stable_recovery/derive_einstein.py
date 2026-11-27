"""Derive the Gowdy wave-map equations and both constraints from the vacuum Einstein equations.

Independent of the manuscript: the only input is the metric form of the master TeX (lines 93-97),
  ds^2 = t^{-1/2} e^{-lam/2} (-dt^2 + dth^2) + t [ e^P (dx + Q dy)^2 + e^{-P} dy^2 ],
from which the Christoffel symbols and the Ricci tensor are computed here with sympy.
Also checks the linearized momentum constraint, the induced-metric determinant and the slice
mean curvature used in the nonuniqueness argument.
"""
import json
import sys

import sympy as sp

t, th, x, y = sp.symbols("t theta x y", positive=True)
coords = [t, th, x, y]
P = sp.Function("P")(t, th)
Q = sp.Function("Q")(t, th)
L = sp.Function("lam")(t, th)

conf = t**sp.Rational(-1, 2) * sp.exp(-L / 2)
g = sp.zeros(4, 4)
g[0, 0] = -conf
g[1, 1] = conf
g[2, 2] = t * sp.exp(P)
g[2, 3] = g[3, 2] = t * sp.exp(P) * Q
g[3, 3] = t * (sp.exp(P) * Q**2 + sp.exp(-P))
ginv = sp.simplify(g.inv())

Gam = [[[sp.simplify(sum(ginv[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b])
                                         - sp.diff(g[b, c], coords[d])) for d in range(4)) / 2)
         for c in range(4)] for b in range(4)] for a in range(4)]


def ricci(b, c):
    expr = 0
    for a in range(4):
        expr += sp.diff(Gam[a][b][c], coords[a]) - sp.diff(Gam[a][a][b], coords[c])
        for d in range(4):
            expr += Gam[a][a][d] * Gam[d][b][c] - Gam[a][c][d] * Gam[d][a][b]
    return sp.simplify(expr)


Ric = sp.zeros(4, 4)
for b in range(4):
    for c in range(b, 4):
        Ric[b, c] = Ric[c, b] = ricci(b, c)

Pt, Pth, Qt, Qth = (sp.diff(P, t), sp.diff(P, th), sp.diff(Q, t), sp.diff(Q, th))
Lt, Lth = sp.diff(L, t), sp.diff(L, th)
inner_t_th = Pt * Pth + sp.exp(2 * P) * Qt * Qth          # <U_t,U_theta> in dP^2+e^{2P}dQ^2
energy = Pt**2 + Pth**2 + sp.exp(2 * P) * (Qt**2 + Qth**2)  # |U_t|^2+|U_theta|^2

out = {"metric": "t^{-1/2}e^{-lam/2}(-dt^2+dth^2)+t[e^P(dx+Qdy)^2+e^{-P}dy^2]"}

# Momentum constraint from R_{t theta}.
lam_th_solution = sp.solve(sp.Eq(Ric[0, 1], 0), Lth)
assert len(lam_th_solution) == 1
lam_th_solution = sp.simplify(lam_th_solution[0])
momentum_residual = sp.simplify(lam_th_solution - (-2 * t * inner_t_th))
factor = sp.simplify(Ric[0, 1] / (Lth + 2 * t * inner_t_th))
out["R_t_theta"] = str(sp.factor(Ric[0, 1]))
out["lambda_theta_from_R_t_theta"] = str(sp.factor(lam_th_solution))
out["lambda_theta_minus_paper"] = str(momentum_residual)
out["R_t_theta_over_(lambda_theta+2t<U_t,U_theta>)"] = str(factor)

# Hamiltonian constraint: G_tt+G_thth = R_tt+R_thth because g_tt=-g_thth.
ham = sp.simplify(Ric[0, 0] + Ric[1, 1])
lam_t_solution = sp.solve(sp.Eq(ham, 0), Lt)
assert len(lam_t_solution) == 1
lam_t_solution = sp.simplify(lam_t_solution[0])
out["lambda_t_from_R_tt+R_thth"] = str(sp.factor(lam_t_solution))
out["lambda_t_minus_paper"] = str(sp.simplify(lam_t_solution - (-t * energy)))

# Orbit block gives the wave map.  Solve R_xx=R_xy=0 for P_tt and Q_tt.
Ptt, Qtt = sp.symbols("Ptt Qtt")
sub2 = {sp.diff(P, t, 2): Ptt, sp.diff(Q, t, 2): Qtt}
eqs = [sp.simplify(Ric[2, 2].subs(sub2)), sp.simplify(Ric[2, 3].subs(sub2))]
sol = sp.solve(eqs, [Ptt, Qtt], dict=True)
assert len(sol) == 1
sol = sol[0]
wave_P = -Pt / t + sp.diff(P, th, 2) + sp.exp(2 * P) * (Qt**2 - Qth**2)
wave_Q = -Qt / t + sp.diff(Q, th, 2) - 2 * (Pt * Qt - Pth * Qth)
out["P_tt_from_Ricci_minus_wavemap"] = str(sp.simplify(sol[Ptt] - wave_P))
out["Q_tt_from_Ricci_minus_wavemap"] = str(sp.simplify(sol[Qtt] - wave_Q))
out["R_yy_consistent_with_wavemap"] = str(sp.simplify(Ric[3, 3].subs(sub2).subs(sol)))
out["off_block_Ricci_vanish_identically"] = all(
    sp.simplify(Ric[i, j]) == 0 for i in (0, 1) for j in (2, 3))

# Remaining Einstein equation (R_tt - R_thth) must follow from the others.
on_shell = {Lth: -2 * t * inner_t_th, Lt: -t * energy}


def reduce_second(expr):
    """Replace lam second derivatives by derivatives of the constraints, then P_tt,Q_tt by the wave map."""
    rules = {
        sp.diff(L, t, 2): sp.diff(-t * energy, t),
        sp.diff(L, th, 2): sp.diff(-2 * t * inner_t_th, th),
        sp.diff(L, t, th): sp.diff(-t * energy, th),
    }
    expr = expr.subs(rules).subs(on_shell)
    expr = expr.subs({sp.diff(P, t, 2): wave_P, sp.diff(Q, t, 2): wave_Q})
    return sp.simplify(expr)


out["R_tt_minus_R_thth_on_shell"] = str(reduce_second(Ric[0, 0] - Ric[1, 1]))
out["all_Ricci_on_shell"] = [str(reduce_second(Ric[i, j])) for i in range(4) for j in range(i, 4)]
integrability = sp.simplify((sp.diff(-t * energy, th) - sp.diff(-2 * t * inner_t_th, t))
                            .subs({sp.diff(P, t, 2): wave_P, sp.diff(Q, t, 2): wave_Q}))
out["constraint_integrability_on_shell"] = str(integrability)

# Linearized momentum constraint: delta(-2t<U_t,U_th>) = -2t(<D_tV,U_th>+<U_t,D_thV>).
eps = sp.symbols("epsilon")
dP = sp.Function("dP")(t, th)
dQ = sp.Function("dQ")(t, th)
lin = sp.diff((-2 * t * inner_t_th).subs({P: P + eps * dP, Q: Q + eps * dQ}).doit(), eps).subs(eps, 0)
lin = sp.simplify(lin.doit())


def covariant(var):
    # Target Christoffels for dP^2+e^{2P}dQ^2: Gamma^P_QQ=-e^{2P}, Gamma^Q_PQ=1.
    Pv, Qv = sp.diff(P, var), sp.diff(Q, var)
    return (sp.diff(dP, var) - sp.exp(2 * P) * Qv * dQ,
            sp.diff(dQ, var) + Pv * dQ + Qv * dP)


def ip(A, B):
    return A[0] * B[0] + sp.exp(2 * P) * A[1] * B[1]


DtV, DthV = covariant(t), covariant(th)
frame_form = -2 * t * (ip(DtV, (Pth, Qth)) + ip((Pt, Qt), DthV))
out["linearized_momentum_minus_covariant_form"] = str(sp.simplify(lin - frame_form))

# Induced metric on t=const, its determinant, lapse and mean curvature.
h = g[1:, 1:]
deth = sp.simplify(h.det())
out["induced_metric_determinant"] = str(deth)
out["determinant_minus_t^{3/2}e^{-lam/2}"] = str(sp.simplify(deth - t**sp.Rational(3, 2) * sp.exp(-L / 2)))
N = sp.sqrt(conf)
# Future unit normal n = N^{-1} d_t (t increasing); K_ij = (1/2N) d_t h_ij for zero shift; H = h^{ij}K_ij.
H = sp.simplify((h.inv() * sp.diff(h, t)).trace() / (2 * N))
out["mean_curvature"] = str(sp.simplify(H))
out["mean_curvature_minus_(3/(2t)-lam_t/2)/(2N)"] = str(
    sp.simplify(H - (sp.Rational(3, 2) / t - Lt / 2) / (2 * N)))
json.dump(out, sys.stdout, indent=2)
print()
