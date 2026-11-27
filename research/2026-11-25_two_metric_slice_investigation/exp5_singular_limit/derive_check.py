"""Independent symbolic derivation of the equations used by the Experiment 5 evaluator.

Starts from the wave map U=(P,Q) into dP^2 + e^{2P} dQ^2 with D_t U_t + U_t/t - D_th U_th = 0
(master eq. (wave)) and checks:
  1. the log-time (tau = -log t) second-order equations used by lowvel_eval.py;
  2. the first-order system of low_velocity_tail.tex (proof, l.69-75) for V, W, X, Y;
  3. the metric quadratures lambda_tau, lambda_th in the positive convention;
  4. the Gowdy-to-Ernst map acts on (V, W, X, Y) as (1-V, -W, -Y, -X), is a symmetry of the system,
     preserves the periodic momentum constraint, and maps the smallness region for v* to that for 1-v*;
  5. the closed-form hyperbolic geodesic used for geodesic-image histories;
  6. the small-t limit of the Dirichlet mode u_k (exact_inhomogeneous.tex eq. (invisible)).
"""
import json

import mpmath as mp
import sympy as sp

t, th, tau = sp.symbols("t theta tau", real=True)
results = {}

# ---- 1. wave map equations from the target Christoffel symbols -------------------------------
Pf, Qf = sp.Function("P")(t, th), sp.Function("Q")(t, th)
coords = sp.symbols("p q")
G = sp.diag(1, sp.exp(2*coords[0]))
Ginv = G.inv()
Gamma = [[[sp.simplify(sum(Ginv[i, l]*(sp.diff(G[l, j], coords[k]) + sp.diff(G[l, k], coords[j])
                                       - sp.diff(G[j, k], coords[l]))/2 for l in range(2)))
           for k in range(2)] for j in range(2)] for i in range(2)]
U = [Pf, Qf]
subsU = {coords[0]: Pf, coords[1]: Qf}


def covariant_second(var):
    return [sp.diff(U[i], var, 2) + sum(Gamma[i][j][k].subs(subsU)*sp.diff(U[j], var)*sp.diff(U[k], var)
                                        for j in range(2) for k in range(2)) for i in range(2)]


Dtt, Dthth = covariant_second(t), covariant_second(th)
wave = [sp.expand(Dtt[i] + sp.diff(U[i], t)/t - Dthth[i]) for i in range(2)]
results["christoffel_nonzero"] = {f"Gamma^{i}_{j}{k}": str(Gamma[i][j][k]) for i in range(2) for j in range(2)
                                  for k in range(2) if Gamma[i][j][k] != 0}

# change variables P(t,th) = p(tau,th), t = e^{-tau}
p, q = sp.Function("p")(tau, th), sp.Function("q")(tau, th)


def to_tau(expr):
    rep = {}
    for F, f in ((Pf, p), (Qf, q)):
        name = F.func
        rep[sp.Derivative(F, (t, 2))] = sp.exp(2*tau)*(sp.diff(f, tau, 2) + sp.diff(f, tau))
        rep[sp.Derivative(F, t)] = -sp.exp(tau)*sp.diff(f, tau)
        rep[sp.Derivative(F, (th, 2))] = sp.diff(f, th, 2)
        rep[sp.Derivative(F, th)] = sp.diff(f, th)
        rep[F] = f
    out = expr.subs(rep).subs(t, sp.exp(-tau))
    return sp.simplify(out)


wave_tau = [to_tau(w) for w in wave]
p_tt = sp.exp(-2*tau)*sp.diff(p, th, 2) + sp.exp(2*p)*(sp.diff(q, tau)**2 - sp.exp(-2*tau)*sp.diff(q, th)**2)
q_tt = (sp.exp(-2*tau)*sp.diff(q, th, 2) - 2*sp.diff(p, tau)*sp.diff(q, tau)
        + 2*sp.exp(-2*tau)*sp.diff(p, th)*sp.diff(q, th))
check_P = sp.simplify(wave_tau[0]*sp.exp(-2*tau) - (sp.diff(p, tau, 2) - p_tt))
check_Q = sp.simplify(wave_tau[1]*sp.exp(-2*tau) - (sp.diff(q, tau, 2) - q_tt))
results["tau_second_order_residuals"] = [str(check_P), str(check_Q)]

# ---- 3. metric quadratures -------------------------------------------------------------------
lam_t = -t*(sp.diff(Pf, t)**2 + sp.diff(Pf, th)**2 + sp.exp(2*Pf)*(sp.diff(Qf, t)**2 + sp.diff(Qf, th)**2))
lam_th = -2*t*(sp.diff(Pf, t)*sp.diff(Pf, th) + sp.exp(2*Pf)*sp.diff(Qf, t)*sp.diff(Qf, th))
lam_tau_expected = (sp.diff(p, tau)**2 + sp.exp(-2*tau)*sp.diff(p, th)**2
                    + sp.exp(2*p)*(sp.diff(q, tau)**2 + sp.exp(-2*tau)*sp.diff(q, th)**2))
lam_th_expected = 2*(sp.diff(p, tau)*sp.diff(p, th) + sp.exp(2*p)*sp.diff(q, tau)*sp.diff(q, th))
results["lambda_tau_residual"] = str(sp.simplify(to_tau(-t*lam_t) - lam_tau_expected))  # d/dtau = -t d/dt
results["lambda_theta_residual"] = str(sp.simplify(to_tau(lam_th) - lam_th_expected))

# ---- 2. first-order system ------------------------------------------------------------------
V = sp.diff(p, tau)
W = sp.exp(-tau)*sp.diff(p, th)
X = sp.exp(p)*sp.diff(q, tau)
Y = sp.exp(p - tau)*sp.diff(q, th)
on_shell = {sp.Derivative(p, (tau, 2)): p_tt, sp.Derivative(q, (tau, 2)): q_tt}


def shell(expr):
    expr = expr.subs(on_shell)
    # mixed third derivatives are absent; differentiate on-shell expressions where needed
    return sp.simplify(sp.expand(expr))


res_V = shell(sp.diff(V, tau) - (sp.exp(-tau)*sp.diff(W, th) + X**2 - Y**2))
res_W = shell(sp.diff(W, tau) - (sp.exp(-tau)*sp.diff(V, th) - W))
res_X = shell(sp.diff(X, tau) - (sp.exp(-tau)*sp.diff(Y, th) - V*X + W*Y))
res_Y = shell(sp.diff(Y, tau) - (sp.exp(-tau)*sp.diff(X, th) + (V - 1)*Y - W*X))
results["first_order_residuals"] = [str(r) for r in (res_V, res_W, res_X, res_Y)]
results["lambda_tau_in_VWXY"] = str(sp.simplify(lam_tau_expected - (V**2 + W**2 + X**2 + Y**2)))
results["lambda_theta_in_VWXY"] = str(sp.simplify(lam_th_expected - 2*sp.exp(tau)*(V*W + X*Y)))

# ---- 4. Ernst map --------------------------------------------------------------------------
# General Gowdy-to-Ernst: Ptil = -P - log t, Qtil_t = t e^{2P} Q_th, Qtil_th = t e^{2P} Q_t (rank_two.tex eq. (ernst)
# for a geodesic image, where e^{2P}Q_t = C w_t and e^{2P}Q_th = C w_th).
Ptil = -Pf - sp.log(t)
Qtil_t = t*sp.exp(2*Pf)*sp.diff(Qf, th)
Qtil_th = t*sp.exp(2*Pf)*sp.diff(Qf, t)
closed = sp.simplify(sp.diff(Qtil_t, th) - sp.diff(Qtil_th, t) + t*sp.exp(2*Pf)*wave[1])
results["ernst_closedness_residual_mod_Q_equation"] = str(closed)
Vt = to_tau(-t*sp.diff(Ptil, t))
Wt = to_tau(t*sp.diff(Ptil, th))
Xt = to_tau(sp.exp(Ptil)*(-t)*Qtil_t)
Yt = to_tau(sp.exp(Ptil)*t*Qtil_th)
results["ernst_action_residuals"] = [str(sp.simplify(Vt - (1 - V))), str(sp.simplify(Wt + W)),
                                     str(sp.simplify(Xt + Y)), str(sp.simplify(Yt + X))]
# symmetry of the first-order system with abstract fields
a1, a2, a3, a4 = [sp.Function(n)(tau, th) for n in "VWXY"]
rhs = lambda v, w, x, y: (sp.exp(-tau)*sp.diff(w, th) + x**2 - y**2, sp.exp(-tau)*sp.diff(v, th) - w,
                          sp.exp(-tau)*sp.diff(y, th) - v*x + w*y, sp.exp(-tau)*sp.diff(x, th) + (v - 1)*y - w*x)
orig = rhs(a1, a2, a3, a4)
img_fields = (1 - a1, -a2, -a4, -a3)
img_rhs = rhs(*img_fields)
img_lhs = [sp.diff(f, tau) for f in img_fields]
# substitute the original equations into the time derivatives of the image
sub = {sp.Derivative(a1, tau): orig[0], sp.Derivative(a2, tau): orig[1],
       sp.Derivative(a3, tau): orig[2], sp.Derivative(a4, tau): orig[3]}
results["ernst_symmetry_residuals"] = [str(sp.simplify((l - r).subs(sub))) for l, r in zip(img_lhs, img_rhs)]
dens = a1*a2 + a3*a4
dens_img = img_fields[0]*img_fields[1] + img_fields[2]*img_fields[3]
results["ernst_momentum_density_change"] = str(sp.simplify(dens_img - dens))  # = -W, zero circle mean
vs = sp.symbols("vstar", positive=True)
results["ernst_smallness_region"] = {
    "Z_image_minus_reflected": [str(sp.simplify((img_fields[0] - (1 - vs)) + (a1 - vs))), "W,X,Y permuted up to sign"],
    "radius_symmetric": str(sp.simplify(sp.Min(vs, 1 - vs) - sp.Min(1 - vs, 1 - (1 - vs))))}
lam_til_tau = sum(f**2 for f in img_fields)
results["ernst_lambda_tau_shift"] = str(sp.simplify(lam_til_tau - (a1**2 + a2**2 + a3**2 + a4**2)))  # 1 - 2V

# ---- 5. closed-form geodesic ------------------------------------------------------------------
w, P0, Q0, g, qq = sp.symbols("w P0 Q0 g q", real=True)
sig = sp.sqrt(g**2 + qq**2)
F = sp.cosh(sig*w) + g/sig*sp.sinh(sig*w)
Pg = P0 + sp.log(F)
Qg = Q0 + sp.exp(-P0)*qq/sig*sp.sinh(sig*w)/F
geo1 = sp.simplify(sp.diff(Pg, w, 2) - sp.exp(2*Pg)*sp.diff(Qg, w)**2)
geo2 = sp.simplify(sp.diff(Qg, w, 2) + 2*sp.diff(Pg, w)*sp.diff(Qg, w))
speed = sp.simplify(sp.diff(Pg, w)**2 + sp.exp(2*Pg)*sp.diff(Qg, w)**2 - sig**2)
current = sp.simplify(sp.exp(2*Pg)*sp.diff(Qg, w) - qq*sp.exp(P0))
results["geodesic"] = {"P_equation": str(geo1), "Q_equation": str(geo2), "speed_minus_sigma2": str(speed),
                       "current_minus_q_e^P0": str(current),
                       "P_w(0)": str(sp.simplify(sp.diff(Pg, w).subs(w, 0))),
                       "e^P0 Q_w(0)": str(sp.simplify(sp.exp(P0)*sp.diff(Qg, w).subs(w, 0)))}

# ---- 6. Dirichlet mode at the singular end ----------------------------------------------------
mp.mp.dps = 50
checks = []
for k, a in ((4, mp.mpf("1.6")), (13, mp.mpf("0.0017397911257597170108")), (1, mp.mpf("4.0e-7"))):
    za = k*a
    for tt in (mp.mpf("1e-10"), mp.mpf("1e-20"), mp.mpf("1e-30")):
        u = mp.pi/2*(mp.besselj(0, za)*mp.bessely(0, k*tt) - mp.bessely(0, za)*mp.besselj(0, k*tt))
        tud = mp.pi/2*k*tt*(-mp.besselj(0, za)*mp.bessely(1, k*tt) + mp.bessely(0, za)*mp.besselj(1, k*tt))
        taus = -mp.log(tt)
        asym = mp.besselj(0, za)*(mp.log(mp.mpf(k)/2) + mp.euler - taus) - mp.pi/2*mp.bessely(0, za)
        checks.append({"k": k, "a": mp.nstr(a, 20), "t": mp.nstr(tt, 3),
                       "u_minus_asymptote": mp.nstr(u - asym, 5),
                       "t_u'_minus_J0(ka)": mp.nstr(tud - mp.besselj(0, za), 5)})
    ua = mp.pi/2*(mp.besselj(0, za)*mp.bessely(0, za) - mp.bessely(0, za)*mp.besselj(0, za))
    aud = mp.pi/2*k*a*(-mp.besselj(0, za)*mp.bessely(1, za) + mp.bessely(0, za)*mp.besselj(1, za))
    checks.append({"k": k, "u(a)": mp.nstr(ua, 5), "a u'(a) - 1": mp.nstr(aud - 1, 5)})
results["dirichlet_mode_asymptotics"] = checks

zero_strings = []
for key in ("tau_second_order_residuals", "first_order_residuals", "ernst_action_residuals",
            "ernst_symmetry_residuals"):
    zero_strings += results[key]
zero_strings += [results["lambda_tau_residual"], results["lambda_theta_residual"],
                 results["lambda_tau_in_VWXY"], results["lambda_theta_in_VWXY"],
                 results["ernst_closedness_residual_mod_Q_equation"]]
zero_strings += [results["geodesic"][k] for k in ("P_equation", "Q_equation", "speed_minus_sigma2",
                                                  "current_minus_q_e^P0")]
results["all_symbolic_residuals_zero"] = all(s == "0" for s in zero_strings)
print(json.dumps(results, indent=1))
