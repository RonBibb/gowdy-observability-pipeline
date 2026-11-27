"""E3/E4 and an exact five-field check of the PDE evaluator.

1. Placements, computed independently with mpmath: the ratio R1 with z5/z1 = 6 (modes 1 and 6,
   identical_velocity_different_modulus.tex l.58-82) and R2 with z2/z1 = 13/6 (modes 6 and 13, rank_two.tex
   l.61-80), z_j the roots of J0(z/R) Y0(z) - Y0(z/R) J0(z).
2. Ernst equal-speed control (E4): limiting speeds of both branches, the pointwise and mean limiting metric
   difference -2 D sgn A, finite-tau means of the exact solution and their extrapolation in 1/tau.
3. Polarized controls (E3, distinct_asymptotic_velocities.tex): one mode per branch, matched energies, placed
   inside the smallness region; induced metrics at both slices, closed-form and PDE limits, the separation.
4. Exact nonvertical near-vertical history inside the region: all five closed-form limits against the PDE.
Usage: python -B validate_controls.py <committed asymptotic_geometry_checks.json>
"""
import json
import math
import sys
import time

import mpmath as mp
import numpy as np

import lowvel_eval as le

DPS = 30


def roots_float(R, count):
    """Float brackets for the first `count` roots, refined in mpmath."""
    from scipy.special import j0, y0
    from scipy.optimize import brentq
    f = lambda z: j0(z/R)*y0(z) - y0(z/R)*j0(z)
    x = np.linspace(0.01, (count + 1)*np.pi/(1 - 1/R), 20000)
    v = f(x)
    out = []
    for a, b, fa, fb in zip(x, x[1:], v, v[1:]):
        if fa*fb < 0:
            out.append(brentq(f, a, b, xtol=1e-15))
            if len(out) == count:
                break
    mp.mp.dps = DPS
    Rm = mp.mpf(R)
    g = lambda z: mp.besselj(0, z/Rm)*mp.bessely(0, z) - mp.bessely(0, z/Rm)*mp.besselj(0, z)
    return [mp.findroot(g, mp.mpf(z)) for z in out]


def solve_ratio(target, i, j, lo, hi):
    """log R with z_j(R)/z_i(R) = target, bisection in float then secant in mpmath."""
    def F(logR):
        z = roots_float(math.exp(logR), j)
        return float(z[j - 1]/z[i - 1]) - target
    a, b = math.log(lo), math.log(hi)
    fa, fb = F(a), F(b)
    assert fa*fb < 0
    for _ in range(60):
        m = (a + b)/2
        fm = F(m)
        if fa*fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
        if b - a < 1e-13:
            break
    mp.mp.dps = DPS

    def Fm(logR):
        R = mp.e**logR
        g = lambda z: mp.besselj(0, z/R)*mp.bessely(0, z) - mp.bessely(0, z/R)*mp.besselj(0, z)
        z0 = roots_float(float(R), j)
        zi = mp.findroot(g, z0[i - 1])
        zj = mp.findroot(g, z0[j - 1])
        return zj/zi - target
    logR = mp.findroot(Fm, (mp.mpf(a), mp.mpf(b)), solver="secant", tol=mp.mpf(10)**(-25))
    R = mp.e**logR
    z = roots_float(float(R), j)
    g = lambda zz: mp.besselj(0, zz/R)*mp.bessely(0, zz) - mp.bessely(0, zz/R)*mp.besselj(0, zz)
    z = [mp.findroot(g, zz) for zz in z]
    return R, z


def u_mode(k, a, t):
    za = k*a
    return mp.pi/2*(mp.besselj(0, za)*mp.bessely(0, k*t) - mp.bessely(0, za)*mp.besselj(0, k*t))


def tu_mode(k, a, t):
    za = k*a
    return mp.pi/2*k*t*(-mp.besselj(0, za)*mp.bessely(1, k*t) + mp.bessely(0, za)*mp.besselj(1, k*t))


# ------------------------------------------------------------------------------------ Ernst control
def ernst_control(committed, R1, z1):
    mp.mp.dps = DPS
    a, b = z1/R1, z1
    A0, eta = mp.mpf("0.025"), mp.mpf("0.035")
    phi = mp.pi*mp.sqrt(2)/2
    g, q = mp.mpf("0.55"), mp.mpf("0.37")
    sigma = mp.sqrt(g*g + q*q)
    D = mp.log((1 + g/sigma)/(1 - g/sigma))
    eps1 = -A0/mp.besselj(0, a)
    eps6 = -A0*eta/mp.besselj(0, 6*a)
    modes = ((1, eps1, mp.mpf(0)), (6, eps6, phi))
    A = lambda th: A0*(mp.cos(th) + eta*mp.cos(6*th + phi))
    zeros = [mp.findroot(A, x) for x in (mp.pi/2, 3*mp.pi/2)]
    # exactly two zeros: |A| >= A0(|cos| - eta) > 0 off the arcs |cos th| <= eta, and on those arcs
    # |A'| >= A0(|sin th| - 6 eta) > 0, so each arc holds one zero
    arcs_ok = bool(mp.sqrt(1 - eta**2) - 6*eta > 0)
    L_plus = zeros[0] + 2*mp.pi - zeros[1]
    mean_sgn = L_plus/mp.pi - 1
    exact_mean = -2*D*mean_sgn

    beta = [mp.besselj(0, k*a)*(mp.log(mp.mpf(k)/2) + mp.euler) - mp.pi/2*mp.bessely(0, k*a) for k, _, _ in modes]

    def w_of(tau, th):
        if tau >= 40:   # u_k = J0(ka)(log(k/2) + gamma - tau) - (pi/2) Y0(ka) + O(t^2 log t), t = e^{-tau}
            return sum(e*(mp.besselj(0, k*a)*(-tau) + bt)*mp.cos(k*th + ph) for (k, e, ph), bt in zip(modes, beta))
        t = mp.e**(-tau)
        return sum(e*u_mode(k, a, t)*mp.cos(k*th + ph) for k, e, ph in modes)

    def logF(w, sign):
        return mp.log(mp.cosh(sigma*w) + sign*(g/sigma)*mp.sinh(sigma*w))

    def metric_difference(tau, th):   # lambda~_+ - lambda~_- = -2 (P_+ - P_-) exactly at every time
        w = w_of(tau, th)
        return -2*(logF(w, 1) - logF(w, -1))

    def mean_at(tau):
        width = 1/(sigma*A0*tau)
        pts = [mp.mpf(0)]
        for z in zeros:
            pts += [z - 16*width, z - 4*width, z - width, z, z + width, z + 4*width, z + 16*width]
        pts = sorted(p for p in pts if 0 <= p <= 2*mp.pi) + [2*mp.pi]
        return mp.quad(lambda th: metric_difference(tau, th), pts)/(2*mp.pi)

    t0 = time.time()
    finite = {}
    for tau in (32, 128, 512, 2048, 8192, 32768):
        finite[str(float(tau))] = mean_at(mp.mpf(tau))
    ladder_taus = [mp.mpf(2)**j for j in range(12, 21)]
    ladder = [mean_at(tau) for tau in ladder_taus]
    # fit M(tau) = M_inf + sum_{m=1}^{4} c_m tau^{-m} on the five largest taus
    use = list(zip(ladder_taus, ladder))[-5:]
    Mtx = mp.matrix([[1] + [tt**(-m) for m in range(1, 5)] for tt, _ in use])
    rhs = mp.matrix([mm for _, mm in use])
    coeffs = mp.lu_solve(Mtx, rhs)
    use4 = list(zip(ladder_taus, ladder))[-6:-1]
    Mtx4 = mp.matrix([[1] + [tt**(-m) for m in range(1, 5)] for tt, _ in use4])
    coeffs4 = mp.lu_solve(Mtx4, mp.matrix([mm for _, mm in use4]))

    # speeds: closed form 1 - sigma |A| on both branches; exact P~_tau at large tau, away from zeros
    def ptau_tilde(tau, th, sign):
        w = w_of(tau, th)
        wtau = sum(e*(-mp.besselj(0, k*a))*mp.cos(k*th + ph) for k, e, ph in modes)   # exact for tau >= 40
        s_, c_ = mp.sinh(sigma*w), mp.cosh(sigma*w)
        Pw = sigma*(s_ + sign*(g/sigma)*c_)/(c_ + sign*(g/sigma)*s_)
        return 1 - Pw*wtau
    speed_checks = {}
    grid = [2*mp.pi*j/720 for j in range(720)]
    far = [th for th in grid if abs(A(th)) > A0/100]
    for tau in (mp.mpf(2000), mp.mpf(20000)):
        diffs = [abs(ptau_tilde(tau, th, 1) - ptau_tilde(tau, th, -1)) for th in far]
        devs = [abs(ptau_tilde(tau, th, 1) - (1 - sigma*abs(A(th)))) for th in far]
        speed_checks[str(float(tau))] = {"max_branch_difference_off_zeros": mp.nstr(max(diffs), 5),
                                         "max_deviation_from_1-sigma|A|": mp.nstr(max(devs), 5)}
    # closed form from the evaluator class on both branches
    theta = np.linspace(0, 2*np.pi, 4096, endpoint=False)
    lim = {}
    for sign in (1, -1):
        bg = le.GeodesicImage(float(a), [(k, float(e), float(ph)) for k, e, ph in modes], P0=0.2, Q0=0.0,
                              g=sign*0.55, q=0.37, ernst=True)
        lim[sign] = bg.limits(theta, integrals=([0, 0], [[0, 0], [0, 0]], [[0, 0], [0, 0]]))
    dv = np.max(np.abs(lim[1]["v"] - lim[-1]["v"]))
    dlam = lim[1]["lambda_inf"] - lim[-1]["lambda_inf"]
    pointwise_err = np.max(np.abs(dlam + 2*float(D)*np.sign(lim[1]["A"])))
    # metric data at both slices: w and Q~_t vanish at the nodes on both branches
    nodes = {}
    for label, t in (("a", a), ("b", b)):
        nodes[label] = {"max|w|": mp.nstr(max(abs(sum(e*u_mode(k, a, t)*mp.cos(k*th + ph) for k, e, ph in modes))
                                                  for th in grid[::8]), 5)}
    # theorem region: the Ernst node data have mean V exactly 1
    sm = {}
    for sign in (1, -1):
        bg = le.GeodesicImage(float(a), [(k, float(e), float(ph)) for k, e, ph in modes], P0=0.2, g=sign*0.55,
                              q=0.37, ernst=True)
        sm[str(sign)] = le.smallness(*bg.Z(float(a), theta), s=3)
    return {
        "a": mp.nstr(a, 20), "b": mp.nstr(b, 20), "ratio_R": mp.nstr(R1, 20), "D": mp.nstr(D, 20),
        "zeros_of_A": [mp.nstr(z, 20) for z in zeros], "exactly_two_zeros_argument_holds": arcs_ok,
        "positive_sign_fraction": mp.nstr(L_plus/(2*mp.pi), 20),
        "exact_limiting_mean_metric_difference": mp.nstr(exact_mean, 20),
        "committed_exact_limiting_mean_metric_difference": committed["asymmetric_pair"]["exact_limiting_mean_metric_difference"],
        "abs_diff_exact_vs_committed": float(abs(exact_mean - committed["asymmetric_pair"]["exact_limiting_mean_metric_difference"])),
        "finite_tau_means_mine": {k: mp.nstr(v, 15) for k, v in finite.items()},
        "finite_tau_means_committed": committed["asymmetric_pair"]["observed_mean_metric_differences"],
        "finite_tau_abs_diff_vs_committed": {k: float(abs(v - committed["asymmetric_pair"]["observed_mean_metric_differences"][k]))
                                             for k, v in finite.items()},
        "ladder_taus": [int(tt) for tt in ladder_taus], "ladder_means": [mp.nstr(m, 20) for m in ladder],
        "extrapolated_M_inf_last5": mp.nstr(coeffs[0], 20), "extrapolated_coefficients_last5": [mp.nstr(c, 8) for c in coeffs],
        "extrapolated_M_inf_previous5": mp.nstr(coeffs4[0], 20),
        "extrapolation_minus_exact": mp.nstr(coeffs[0] - exact_mean, 5),
        "extrapolation_stability": mp.nstr(coeffs[0] - coeffs4[0], 5),
        "closed_form_max_branch_speed_difference": float(dv),
        "closed_form_pointwise_metric_difference_error_vs_-2Dsgn(A)": float(pointwise_err),
        "closed_form_mean_metric_difference_4096_grid": float(np.mean(dlam)),
        "exact_solution_speed_checks": speed_checks,
        "node_checks": nodes,
        "limiting_speed_range": [float(np.min(lim[1]["v"])), float(np.max(lim[1]["v"]))],
        "smallness_at_initial_node": sm,
        "seconds": time.time() - t0}


# -------------------------------------------------------------------------------- polarized controls
def polarized_pair(label, a, b, k_lo, k_hi, mu=0.45, target_ratio=0.5, n=96, ld=True):
    t0 = time.time()
    mp.mp.dps = DPS
    am, bm = mp.mpf(a), mp.mpf(b)
    energies, equip = {}, {}
    for k in (k_lo, k_hi):
        E1 = mp.quad(lambda t: t*(tu_mode(k, am, t)/t)**2, [am, (am + bm)/2, bm])
        E2 = mp.quad(lambda t: t*k*k*u_mode(k, am, t)**2, [am, (am + bm)/2, bm])
        energies[k], equip[k] = E1 + E2, E1 - E2
    delta = le.delta_radius(3, mu)
    eps_hi = target_ratio*delta*math.sqrt(2)/(1 + k_hi**2)**1.5
    eps_lo = eps_hi*float(mp.sqrt(energies[k_hi]/energies[k_lo]))
    branches = {}
    theta = np.linspace(0, 2*np.pi, n, endpoint=False)
    for k, e in ((k_lo, eps_lo), (k_hi, eps_hi)):
        bg = le.GeodesicImage(a, [(k, e, 0.0)], P0=0.0, Q0=0.0, g=1.0, q=0.0, c0=-mu, lam_anchor=0.0)
        Z = bg.Z(a, theta)
        sm = le.smallness(*Z, s=3)
        lim = bg.limits(theta)
        tau0 = bg.tau0
        P, Q, Pt, Qt = bg.fields(a, theta)
        solver = le.TauSolver(n, real_dtype=np.longdouble if ld else np.float64, c=mu)
        run = le.run_limits(solver, tau0, P, Pt, Q, Qt, [24., 36., 48.])
        pde = [np.asarray(x, dtype=float) for x in run["base"][-1]]
        pde36 = [np.asarray(x, dtype=float) for x in run["base"][1]]
        closed = [lim[f] for f in le.FIELD_NAMES]
        # metric at b: lambda(b) = lambda(a) - int_a^b t (w_t^2 + w_th^2) dt at sample angles
        lam_b = []
        for th in (mp.mpf(0), mp.mpf("0.7"), mp.mpf("2.1")):
            def integrand(t, th=th, k=k, e=mp.mpf(e)):
                wt = -mu/t + e*tu_mode(k, am, t)/t*mp.cos(k*th)
                wth = -e*k*u_mode(k, am, t)*mp.sin(k*th)
                return t*(wt*wt + wth*wth)
            lam_b.append(-mp.quad(integrand, [am, (am + bm)/2, bm]))
        Pb = bg.fields(b, theta)[0]
        branches[k] = {
            "eps": e, "smallness": sm,
            "P_a_range": [float(np.min(P)), float(np.max(P))], "P_b_range": [float(np.min(Pb)), float(np.max(Pb))],
            "lambda_b_samples": [mp.nstr(x, 20) for x in lam_b],
            "lambda_b_predicted": mp.nstr(-(mu**2*mp.log(bm/am) + e**2*energies[k]/2), 20),
            "closed_form_v": lim["v"], "closed_form_lambda": lim["lambda_inf"], "closed_form_p": lim["p"],
            "pde_minus_closed_max_abs_depth48": [float(np.max(np.abs(x - y))) for x, y in zip(pde, closed)],
            "pde_depth36_vs_48_max_abs": [float(np.max(np.abs(x - y))) for x, y in zip(pde36, pde)],
            "profile_formula_error": float(np.max(np.abs(lim["v"] - (mu - e*float(mp.besselj(0, k*am))*np.cos(k*theta))))),
            "v_range": [float(np.min(lim["v"])), float(np.max(lim["v"]))]}
    lo, hi = branches[k_lo], branches[k_hi]
    dv = lo["closed_form_v"] - hi["closed_form_v"]
    dlam = lo["closed_form_lambda"] - hi["closed_form_lambda"]
    amp_min = min(abs(eps_lo*float(mp.besselj(0, k_lo*am))), abs(eps_hi*float(mp.besselj(0, k_hi*am))))
    lam_b_all = [float(x) for br in branches.values() for x in br["lambda_b_samples"]]
    out = {"label": label, "a": a, "b": b, "modes": [k_lo, k_hi], "mu": mu,
           "energies": {str(k): mp.nstr(v, 20) for k, v in energies.items()},
           "equipartition_defect": {str(k): mp.nstr(v, 5) for k, v in equip.items()},
           "branches": {str(k): {kk: (vv.tolist() if isinstance(vv, np.ndarray) and vv.size > 8 and False else vv)
                                 for kk, vv in br.items() if kk not in ("closed_form_v", "closed_form_lambda", "closed_form_p")}
                        for k, br in branches.items()},
           "sup_speed_difference": float(np.max(np.abs(dv))), "half_min_mode_amplitude": 0.5*amp_min,
           "mean_limiting_metric_difference": float(np.mean(dlam)), "sup_limiting_metric_difference": float(np.max(np.abs(dlam))),
           "lambda_b_spread_across_angles_and_branches": max(lam_b_all) - min(lam_b_all),
           "seconds": time.time() - t0}
    out["E3_support"] = bool(
        out["sup_speed_difference"] >= out["half_min_mode_amplitude"]
        and max(br["profile_formula_error"] for br in branches.values()) <= 1e-10
        and all(0 < br["v_range"][0] and br["v_range"][1] < 1 for br in branches.values())
        and out["lambda_b_spread_across_angles_and_branches"] <= 1e-12
        and all(abs(br["P_b_range"][1] - br["P_b_range"][0]) <= 1e-12 for br in branches.values()))
    return out


# --------------------------------------------------------------- exact nonvertical history in the region
def nonvertical_check(n=64, ld=True):
    t0 = time.time()
    alpha = 1e-3
    bg = le.GeodesicImage(0.5, [(2, 2e-5, 0.3), (3, 1e-5, 1.1)], P0=0.1, Q0=0.2, g=math.cos(alpha),
                          q=math.sin(alpha), c0=-0.4, lam_anchor=0.0)
    theta = np.linspace(0, 2*np.pi, n, endpoint=False)
    sm = le.smallness(*bg.Z(0.5, theta), s=3)
    lim = bg.limits(theta)
    P, Q, Pt, Qt = bg.fields(0.5, theta)
    solver = le.TauSolver(n, real_dtype=np.longdouble if ld else np.float64, c=0.4)
    run = le.run_limits(solver, bg.tau0, P, Pt, Q, Qt, [36., 48., 60.])
    pde = [np.asarray(x, dtype=float) for x in run["base"][-1]]
    pde48 = [np.asarray(x, dtype=float) for x in run["base"][1]]
    closed = [lim[f] for f in le.FIELD_NAMES]
    scale = [float(np.max(np.abs(c))) for c in closed]
    return {"background": "near-vertical geodesic alpha=1e-3, c0=-0.4, modes (2,2e-5,0.3),(3,1e-5,1.1), a=0.5",
            "smallness": sm, "momentum_defect": run["momentum_defect"],
            "pde_minus_closed_max_abs_depth60": dict(zip(le.FIELD_NAMES, [float(np.max(np.abs(x - y))) for x, y in zip(pde, closed)])),
            "field_scales": dict(zip(le.FIELD_NAMES, scale)),
            "pde_depth48_vs_60_max_abs": dict(zip(le.FIELD_NAMES, [float(np.max(np.abs(x - y))) for x, y in zip(pde48, pde)])),
            "momentum_identity_H1_closed_form": le.momentum_identity_error(le.Spectral(n), closed),
            "momentum_identity_H1_pde": le.momentum_identity_error(solver.sp, run["base"][-1]),
            "seconds": time.time() - t0}


def main():
    committed = json.load(open(sys.argv[1]))
    t0 = time.time()
    R1, z = solve_ratio(6, 1, 5, 64, 1e10)
    R2, z2 = solve_ratio(mp.mpf(13)/6, 1, 2, 1.1, 1e4)
    a2, b2 = z2[0]/6/R2, z2[0]/6
    placements = {"R1_z5_over_z1_eq_6": {"R": mp.nstr(R1, 20), "z1": mp.nstr(z[0], 20), "z5": mp.nstr(z[4], 20),
                                         "a": mp.nstr(z[0]/R1, 20), "b": mp.nstr(z[0], 20),
                                         "committed_a": committed["asymmetric_pair"]["a"],
                                         "committed_b": committed["asymmetric_pair"]["b"]},
                  "R2_z2_over_z1_eq_13/6": {"R": mp.nstr(R2, 20), "a": mp.nstr(a2, 20), "b": mp.nstr(b2, 20),
                                            "exp2_interval_a": "0.0017397911257597170108",
                                            "exp2_interval_b": "0.45393366671562574015",
                                            "rel_diff_a_vs_exp2": float(abs(a2/mp.mpf("0.0017397911257597170108") - 1)),
                                            "rel_diff_b_vs_exp2": float(abs(b2/mp.mpf("0.45393366671562574015") - 1))}}
    report = {"placements": placements, "placement_seconds": time.time() - t0}
    report["ernst_equal_speed_control"] = ernst_control(committed, R1, z[0])
    report["polarized_R1_modes_1_6"] = polarized_pair("R1", float(z[0]/R1), float(z[0]), 1, 6)
    report["polarized_R2_modes_6_13"] = polarized_pair("R2", float(a2), float(b2), 6, 13)
    report["nonvertical_exact_vs_pde"] = nonvertical_check()
    e = report["ernst_equal_speed_control"]
    report["verdict"] = {
        "E4_support": bool(e["closed_form_max_branch_speed_difference"] == 0.0
                           and e["abs_diff_exact_vs_committed"] <= 1e-10
                           and abs(float(e["extrapolation_minus_exact"])) <= 1e-6
                           and all(float(v["max_branch_difference_off_zeros"]) <= 1e-10
                                   for v in e["exact_solution_speed_checks"].values())),
        "E3_support_R1": report["polarized_R1_modes_1_6"]["E3_support"],
        "E3_support_R2": report["polarized_R2_modes_6_13"]["E3_support"]}
    report["total_seconds"] = time.time() - t0
    print(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
