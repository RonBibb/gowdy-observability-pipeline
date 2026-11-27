"""Exact (sympy) checks of the two-mode Gowdy-to-Ernst collision (rank_two.tex) in the master's conventions.

Conventions (master TeX 80-97, derived in ../exp2_stable_recovery/derive_einstein.py): vacuum is equivalent to
  P_tt + P_t/t - P_thth - e^{2P}(Q_t^2-Q_th^2) = 0,  Q_tt + Q_t/t - Q_thth + 2(P_tQ_t - P_thQ_th) = 0,
  lam_t = -t(|U_t|^2+|U_th|^2),  lam_th = -2t<U_t,U_th>.
Checks: (1) the Ernst map P~=-P-log t, dQ~ = t e^{2P}(Q_th dt + Q_t dth), lam~ = lam-2P-log t+C0 sends vacuum
seeds to vacuum; (2) the geodesic seed; (3) the two-mode phase w = A6 u6 sin(6th) + A13 u13 sin(13th+phi):
periodicity, zero momentum flux, nodes; (4) agreement of both induced metrics and Q~_t at any slice where
w = w_th = 0, and the P~_t(a) gap; (5) mean curvature with det h = t^{3/2}e^{-lam/2}; (6) every quotient-circle
shift/reflection combined with every horocycle-preserving isometry (Q~ -> +-Q~ + const); (7) controls.
"""
import json
import sys

import sympy as sp

t, th = sp.symbols("t theta", positive=True)
C0 = sp.symbols("C0")
out = {}

# ---------------------------------------------------------------- (1) Ernst map on a general seed
P = sp.Function("P")(t, th)
Q = sp.Function("Q")(t, th)
L = sp.Function("lam")(t, th)
Pt, Pth, Qt, Qth = sp.diff(P, t), sp.diff(P, th), sp.diff(Q, t), sp.diff(Q, th)
wave_P = -Pt / t + sp.diff(P, th, 2) + sp.exp(2 * P) * (Qt**2 - Qth**2)          # = P_tt on shell
wave_Q = -Qt / t + sp.diff(Q, th, 2) - 2 * (Pt * Qt - Pth * Qth)                   # = Q_tt on shell
on_shell_2 = {sp.diff(P, t, 2): wave_P, sp.diff(Q, t, 2): wave_Q}
lam_t = -t * (Pt**2 + Pth**2 + sp.exp(2 * P) * (Qt**2 + Qth**2))
lam_th = -2 * t * (Pt * Pth + sp.exp(2 * P) * Qt * Qth)


def shell(expr):
    expr = expr.subs({sp.diff(L, t): lam_t, sp.diff(L, th): lam_th})
    for _ in range(3):
        expr = expr.subs(on_shell_2)
    return sp.simplify(expr)


Pe = -P - sp.log(t)
Qe_t = t * sp.exp(2 * P) * Qth
Qe_th = t * sp.exp(2 * P) * Qt
out["ernst_dQ_closed"] = str(shell(sp.diff(Qe_t, th) - sp.diff(Qe_th, t)))
Qe_tt, Qe_thth = sp.diff(Qe_t, t), sp.diff(Qe_th, th)
Pe_t, Pe_th = sp.diff(Pe, t), sp.diff(Pe, th)
res_P = sp.diff(Pe, t, 2) + Pe_t / t - sp.diff(Pe, th, 2) - sp.exp(2 * Pe) * (Qe_t**2 - Qe_th**2)
res_Q = Qe_tt + Qe_t / t - Qe_thth + 2 * (Pe_t * Qe_t - Pe_th * Qe_th)
out["ernst_wave_P_residual"] = str(shell(res_P))
out["ernst_wave_Q_residual"] = str(shell(res_Q))
Le = L - 2 * P - sp.log(t) + C0
cons_t = sp.diff(Le, t) + t * (Pe_t**2 + Pe_th**2 + sp.exp(2 * Pe) * (Qe_t**2 + Qe_th**2))
cons_th = sp.diff(Le, th) + 2 * t * (Pe_t * Pe_th + sp.exp(2 * Pe) * Qe_t * Qe_th)
out["ernst_hamiltonian_constraint_residual"] = str(shell(cons_t))
out["ernst_momentum_constraint_residual"] = str(shell(cons_th))

# ---------------------------------------------------------------- (2) geodesic seed
w = sp.symbols("w", real=True)
P0, Q0 = sp.symbols("P0 Q0", real=True)
g, q = sp.symbols("g q", nonzero=True, real=True)
sig = sp.sqrt(g**2 + q**2)


def geodesic(gs):
    u = sp.cosh(sig * w) + gs / sig * sp.sinh(sig * w)
    return P0 + sp.log(u), Q0 + sp.exp(-P0) * q * sp.sinh(sig * w) / (sig * u)


geo = {}
for name, gs in (("plus", g), ("minus", -g)):
    Pw, Qw = geodesic(gs)
    dP, dQ = sp.diff(Pw, w), sp.diff(Qw, w)
    geo[name] = {
        "geodesic_P_eq": str(sp.simplify(sp.diff(Pw, w, 2) - sp.exp(2 * Pw) * dQ**2)),
        "geodesic_Q_eq": str(sp.simplify(sp.diff(Qw, w, 2) + 2 * dP * dQ)),
        "speed_squared_minus_sigma^2": str(sp.simplify(dP**2 + sp.exp(2 * Pw) * dQ**2 - sig**2)),
        "current_e^{2P}Q_w_minus_q e^{P0}": str(sp.simplify(sp.exp(2 * Pw) * dQ - q * sp.exp(P0))),
        "value_at_0": [str(sp.simplify(Pw.subs(w, 0))), str(sp.simplify(Qw.subs(w, 0)))],
        "frame_velocity_at_0_(dP, e^{P0} dQ)": [str(sp.simplify(dP.subs(w, 0))),
                                                str(sp.simplify((sp.exp(P0) * dQ).subs(w, 0)))],
    }
out["geodesic_seed"] = geo
Pplus, _ = geodesic(g)
Pminus, _ = geodesic(-g)
out["branch_flip_identity_P(-w;g)-P(w;-g)"] = str(sp.simplify(Pplus.subs(w, -w) - Pminus))

# ---------------------------------------------------------------- (3) two-mode phase
a = sp.symbols("a", positive=True)
A6, A13, phi = sp.symbols("A6 A13 phi", real=True)
u6, u13 = sp.Function("u6")(t), sp.Function("u13")(t)
ode = {sp.diff(u6, t, 2): -sp.diff(u6, t) / t - 36 * u6, sp.diff(u13, t, 2): -sp.diff(u13, t) / t - 169 * u13}
W = A6 * u6 * sp.sin(6 * th) + A13 * u13 * sp.sin(13 * th + phi)
Wt, Wth = sp.diff(W, t), sp.diff(W, th)
out["phase_EPD_residual"] = str(sp.simplify((sp.diff(W, t, 2) + Wt / t - sp.diff(W, th, 2)).subs(ode)))
out["phase_theta_mean"] = str(sp.simplify(sp.integrate(W, (th, 0, 2 * sp.pi))))
out["phase_t_mean"] = str(sp.simplify(sp.integrate(Wt, (th, 0, 2 * sp.pi))))
flux = sp.integrate(sp.expand(Wt * Wth), (th, 0, 2 * sp.pi))
out["momentum_flux_integral_of_w_t w_theta"] = str(sp.simplify(flux))
# Bessel profile: u_k = (pi/2)[J0(ka)Y0(kt) - Y0(ka)J0(kt)] solves the EPD radial ODE and vanishes at a.
k = sp.symbols("k", positive=True)
uk = sp.pi / 2 * (sp.besselj(0, k * a) * sp.bessely(0, k * t) - sp.bessely(0, k * a) * sp.besselj(0, k * t))
ode_res = sp.simplify(sp.expand_func(sp.diff(uk, t, 2) + sp.diff(uk, t) / t + k**2 * uk))
out["bessel_profile_ODE_residual"] = str(ode_res)
out["bessel_profile_at_a"] = str(sp.simplify(uk.subs(t, a)))
# Ernst Q~ for the phase: Q~ = -C t sum (A_k/k) u_k' cos(k th + s_k); check dQ~ = C t (w_th dt + w_t dth).
Cc = sp.symbols("C", nonzero=True)
Qe = -Cc * t * (A6 / 6 * sp.diff(u6, t) * sp.cos(6 * th) + A13 / 13 * sp.diff(u13, t) * sp.cos(13 * th + phi))
out["Q~_t_minus_C t w_theta"] = str(sp.simplify((sp.diff(Qe, t) - Cc * t * Wth).subs(ode)))
out["Q~_theta_minus_C t w_t"] = str(sp.simplify(sp.diff(Qe, th) - Cc * t * Wt))
out["Q~_theta_mean"] = str(sp.simplify(sp.integrate(Qe, (th, 0, 2 * sp.pi))))

# ---------------------------------------------------------------- (4) agreement at a node slice
# On a slice where w = w_theta = 0 identically (u6 = u13 = 0 there), with w_t = Wt0(theta):
wt0 = sp.Function("wt0")(th)
lam_seed_t = sp.Function("lam_seed_t")(th)   # seed lambda_t on that slice: -sigma^2 t w_t^2, branch independent
fields = {}
for name, Pfun in (("plus", Pplus), ("minus", Pminus)):
    Pw = sp.diff(Pfun, w)
    P_node = sp.simplify(Pfun.subs(w, 0))
    Pt_node = sp.simplify(Pw.subs(w, 0) * wt0)
    fields[name] = {"P~": -P_node - sp.log(t), "P~_t": -Pt_node - 1 / t,
                    "lam~_minus_seed_lam": -2 * P_node - sp.log(t) + C0,
                    "Q~_t": sp.simplify((Cc * t * Wth).subs({u6: 0, u13: 0})),
                    "lam~_t": lam_seed_t - 2 * Pt_node - 1 / t}
out["node_slice_P~_difference"] = str(sp.simplify(fields["plus"]["P~"] - fields["minus"]["P~"]))
out["node_slice_lam~_difference"] = str(sp.simplify(fields["plus"]["lam~_minus_seed_lam"]
                                                    - fields["minus"]["lam~_minus_seed_lam"]))
out["node_slice_Q~_t_both"] = [str(fields["plus"]["Q~_t"]), str(fields["minus"]["Q~_t"])]
out["node_slice_P~_t_difference_plus_minus"] = str(sp.simplify(fields["plus"]["P~_t"] - fields["minus"]["P~_t"]))
# initial slice: w_t(a) = (1/a)(A6 sin 6th + A13 sin(13th+phi)) since u_k(a)=0, a u_k'(a)=1
wt_a = (A6 * sp.sin(6 * th) + A13 * sp.sin(13 * th + phi)) / a
out["initial_P~_t_gap_formula"] = str(sp.simplify((fields["plus"]["P~_t"] - fields["minus"]["P~_t"]).subs(wt0, wt_a)))

# ---------------------------------------------------------------- (5) mean curvature, corrected determinant
Lv = sp.symbols("Lambda", real=True)       # common lam~ on the slice
lapse = (t**sp.Rational(-1, 2) * sp.exp(-Lv / 2)) ** sp.Rational(1, 2)
def mean_curv(lt):
    return (sp.Rational(3, 2) / t - lt / 2) / (2 * lapse)
Hp = mean_curv(fields["plus"]["lam~_t"])
Hm = mean_curv(fields["minus"]["lam~_t"])
out["H_plus_minus_H_minus"] = str(sp.simplify(Hp - Hm))
out["H_plus_minus_H_minus_over_(g w_t/N)"] = str(sp.simplify((Hp - Hm) / (g * wt0 / lapse)))
out["H_formula_plus"] = str(sp.simplify(Hp))
# with the historical wrong sign det = t^{3/2} e^{+lam/2}: H' = (3/(2t) + lam_t/2)/(2N)
Hp_old = (sp.Rational(3, 2) / t + fields["plus"]["lam~_t"] / 2) / (2 * lapse)
Hm_old = (sp.Rational(3, 2) / t + fields["minus"]["lam~_t"] / 2) / (2 * lapse)
out["H_difference_with_historical_sign"] = str(sp.simplify(Hp_old - Hm_old))

# ---------------------------------------------------------------- (6) symmetry candidates
# F(theta) = al6 cos(6th) + al13 cos(13th+phi) (mean-zero initial Q~).  Candidate: theta -> eps*theta + c and
# Q~ -> epsp*Q~ + const (all hyperbolic isometries preserving the horocycle P~ = const).  Exact Fourier matching:
#   eps=+1: e^{6ic} = epsp, e^{13ic} = epsp;   eps=-1: e^{6ic} = epsp, e^{-i(2phi+13c)} = epsp.
cands = []
n = sp.symbols("n", integer=True)
for eps in (1, -1):
    for epsp in (1, -1):
        target = 0 if epsp == 1 else sp.pi       # e^{i x} = epsp  <=>  x = target mod 2pi
        if eps == 1:
            # 6c = target + 2pi m6, 13c = target + 2pi m13  =>  c = (target + 2pi m6)/6, need 13c - target in 2piZ
            sols = []
            for m6 in range(6):
                c = (target + 2 * sp.pi * m6) / 6
                if sp.simplify((13 * c - target) / (2 * sp.pi)).is_integer:
                    sols.append(str(c))
            cands.append({"eps": eps, "epsp": epsp, "solutions_c_mod_2pi": sols,
                          "condition_on_phi": "none (independent of phi)"})
        else:
            phis = set()
            for m6 in range(12):
                c = (target + 2 * sp.pi * m6) / 6
                # -(2 phi + 13 c) = target mod 2pi  =>  phi = -(13c + target)/2 mod pi
                ph = sp.nsimplify(sp.Mod(-(13 * c + target) / 2, sp.pi))
                phis.add(ph)
            cands.append({"eps": eps, "epsp": epsp,
                          "phi_values_mod_pi_admitting_a_solution": sorted(str(p) for p in phis),
                          "phi=pi*sqrt(2)_admits": any(sp.simplify(sp.Mod(sp.pi * sp.sqrt(2), sp.pi) - p) == 0
                                                       for p in phis)})
out["symmetry_candidates"] = cands
twelfths = [sp.pi * j / 12 for j in range(12)]
dist = min(abs(sp.N(sp.Mod(sp.pi * sp.sqrt(2), sp.pi) - p, 30)) for p in twelfths + [sp.pi])
out["distance_phi_to_(pi/12)Z_mod_pi"] = str(sp.N(dist, 15))
sixths = [sp.pi * j / 6 for j in range(6)]
dist6 = min(abs(sp.N(sp.Mod(sp.pi * sp.sqrt(2), sp.pi) - p, 30)) for p in sixths + [sp.pi])
out["distance_phi_to_(pi/6)Z_mod_pi"] = str(sp.N(dist6, 15))

# Reflection case with epsp=-1 (phi in pi/12 + (pi/6)Z): it preserves w_t(a) and flips the branch sign of
# P~_t, so mean curvature excludes it; with epsp=+1 (phi in (pi/6)Z) it maps w -> -w and is an exchange.
th_c = sp.symbols("c", real=True)
def reflected_wt(phi_val, c_val):
    return sp.simplify(wt_a.subs({phi: phi_val, th: -th + c_val}) )
ex = {}
for phi_val, c_val, label in ((sp.pi / 6, None, "phi=pi/6 (epsp=+1)"), (sp.pi / 12, None, "phi=pi/12 (epsp=-1)")):
    # find c from the Fourier conditions
    target = 0 if label.endswith("+1)") else sp.pi
    found = None
    for m6 in range(12):
        c = (target + 2 * sp.pi * m6) / 6
        if sp.simplify((-(2 * phi_val + 13 * c) - target) / (2 * sp.pi)).is_integer:
            found = c
            break
    F = sp.cos(6 * th) * A6 + A13 * sp.cos(13 * th + phi_val)
    epsp = 1 if target == 0 else -1
    ex[label] = {"c": str(found),
                 "F(-theta+c) - epsp F(theta)": str(sp.simplify(sp.expand_trig(F.subs(th, -th + found) - epsp * F))),
                 "w_t(a,-theta+c) + w_t(a,theta)": str(sp.simplify(sp.expand_trig(
                     reflected_wt(phi_val, found) + wt_a.subs(phi, phi_val)))),
                 "w_t(a,-theta+c) - w_t(a,theta)": str(sp.simplify(sp.expand_trig(
                     reflected_wt(phi_val, found) - wt_a.subs(phi, phi_val))))}
out["reflection_cases"] = ex

# ---------------------------------------------------------------- (7) controls
# (i) circular loop: U_pm = exp_{U0}(R(t)[+-cos(k th) e_P + sin(k th) e_Q]); the reflection th -> pi/k - th
kk = sp.symbols("k", positive=True, integer=True)
dirp = (sp.cos(kk * th), sp.sin(kk * th))
dirm = (-sp.cos(kk * th), sp.sin(kk * th))
refl = [sp.simplify(sp.expand_trig(x.subs(th, sp.pi / kk - th)) - y) for x, y in zip(dirp, dirm)]
out["circular_loop_U+(pi/k-theta)_direction_minus_U-(theta)"] = [str(r) for r in refl]
# lambda: U_t radial, U_theta angular -> <U_t,U_theta> = 0 and |U_t|^2+|U_th|^2 = R_t^2 + k^2 sinh^2 R, both branches
out["circular_loop_metric_potential"] = "theta-independent and branch-independent (orthogonal radial/angular derivatives)"
# (ii) two-mode pair with phi = 0: theta -> -theta exchanges the histories exactly
W0 = W.subs(phi, 0)
out["phi0_w(-theta)+w(theta)"] = str(sp.simplify(W0.subs(th, -th) + W0))
Qe0 = Qe.subs(phi, 0)
out["phi0_Q~(-theta)-Q~(theta)"] = str(sp.simplify(Qe0.subs(th, -th) - Qe0))
seed_lam_th0 = -2 * sig**2 * t * sp.diff(W0, t) * sp.diff(W0, th)
out["phi0_seed_lam_theta_is_odd_(sum)"] = str(sp.simplify(seed_lam_th0.subs(th, -th) + seed_lam_th0))
json.dump(out, sys.stdout, indent=2)
print()
