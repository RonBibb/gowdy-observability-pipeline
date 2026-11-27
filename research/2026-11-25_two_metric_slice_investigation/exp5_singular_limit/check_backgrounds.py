"""E5: the low-velocity smallness condition on the paper's inhomogeneous backgrounds.

Exact fields from closed forms (lowvel_eval.GeodesicImage), never from the paper's drivers. For each background:
rho = min over v* of ||Z(tau0)||_{H^3}/delta_3(v*) at the initial node (tau0 = -log a), and the minimum of rho over
later slices tau in [tau0, tau0 + 40] (composition with the regular-time evolution would allow any later slice).
Structural bound: if the circle mean of V at a slice is 0 or 1, rho >= 16 A_3 = 245.1 there, whatever the
amplitude, since ||Z|| >= |mean V - v*| >= min(v*, 1 - v*).
Usage: python -B check_backgrounds.py
"""
import json
import math
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, y0

import lowvel_eval as le

N = 4096
THETA = np.linspace(0, 2*np.pi, N, endpoint=False)


def node_first_dirichlet(ratio, k):
    """a with u_k(a)=0 and u_k(ratio*a)=0 at the first Dirichlet frequency (check_exact_collision placement)."""
    det = lambda z: j0(z)*y0(ratio*z) - y0(z)*j0(ratio*z)
    x = np.linspace(1e-4, 4*math.pi/(ratio - 1), 4096)
    v = det(x)
    i = next(i for i in range(len(x) - 1) if v[i]*v[i + 1] < 0)
    z = brentq(det, x[i], x[i + 1], xtol=1e-15)
    return z/k


def tuned_null_transport_a(mode=4, gap=15*math.pi/64):
    def f(a):
        za = mode*a
        t = a + gap
        return math.pi/2*(j0(za)*y0(mode*t) - y0(za)*j0(mode*t))
    return brentq(f, 1e-7, 1., xtol=1e-15)


def row2_geodesics():
    sigma1 = 0.95
    q = sigma1/math.cosh(1.5*sigma1)
    g1 = -sigma1*math.tanh(1.5*sigma1)
    F = lambda g: math.cosh(math.hypot(g, q)*3) + g/math.hypot(g, q)*math.sinh(math.hypot(g, q)*3) - 1
    g2 = brentq(F, g1 + 1e-9, -1e-9, xtol=1e-15)
    return q, g1, g2


def evaluate(bg, label, scan=True, extra=None):
    t0 = time.time()
    Z = bg.Z(bg.a, THETA)
    sm = le.smallness(*Z, s=3)
    sm4 = le.smallness(*Z, s=4)
    rec = {"label": label, "a": bg.a, "tau0": bg.tau0, "modes": bg.modes, "P0": bg.P0, "g": bg.g, "q": bg.q,
           "c0": bg.c0, "ernst": bg.ernst,
           "at_initial_node_s3": sm, "at_initial_node_s4_ratio": sm4["ratio_rho"],
           "structural_bound_from_mean_V": le.structural_lower_bound(sm["mean_V"]) if sm["mean_V"] in (0.0, 1.0) or
           abs(sm["mean_V"]) < 1e-12 or abs(sm["mean_V"] - 1) < 1e-12 else None}
    if bg.ernst:
        rec["e^{2 Ptilde(a)}"] = math.exp(-2*bg.P0)/bg.a**2
    if scan:
        taus = bg.tau0 + np.arange(0., 40.01, 0.5)
        ratios = []
        for tau in taus:
            Zt = bg.Z(math.exp(-tau), THETA)
            ratios.append(le.smallness(*Zt, s=3)["ratio_rho"])
        i = int(np.argmin(ratios))
        rec["later_slices"] = {"tau_minus_tau0": (taus - bg.tau0).tolist()[::8], "rho": ratios[::8],
                               "min_rho": ratios[i], "at_tau_minus_tau0": float(taus[i] - bg.tau0)}
    lim = bg.limits(THETA, integrals=None) if not bg.ernst and len(bg.modes) <= 2 and bg.a > 1e-3 else None
    if lim is not None:
        rec["limiting_speed_range"] = [float(np.min(lim["v"])), float(np.max(lim["v"]))]
    elif bg.ernst:
        A, _ = bg.asymptotic_AB(THETA)
        v = 1 - bg.sigma*np.abs(A)
        rec["limiting_speed_range"] = [float(np.min(v)), float(np.max(v))]
    if extra:
        rec.update(extra)
    rec["seconds"] = time.time() - t0
    return rec


def main():
    t_start = time.time()
    out = {"grid": N, "A_3": le.A_s(3), "16A_3": 16*le.A_s(3), "delta_3_max": le.delta_radius(3, 0.5)}
    records = []
    # Experiment 3 background: Ernst node history of check_ernst_both_velocities.py, both members of the pair
    for eps in (0.03, 0.06, 0.12, 0.24):
        for sgn in (1, -1):
            bg = le.GeodesicImage(1.6, [(4, eps, 0.0)], P0=0.2, g=sgn*0.55, q=0.37, ernst=True)
            records.append(evaluate(bg, f"exp3/check_ernst_both_velocities Ernst a=1.6 k=4 eps={eps} branch {sgn:+d}",
                                    scan=(eps == 0.12)))
    bg = le.GeodesicImage(1.6, [(4, 0.12, 0.0)], P0=0.2, g=0.55, q=0.37, ernst=False)
    records.append(evaluate(bg, "exp3 background's geodesic-image parent (seed) a=1.6 k=4 eps=0.12", scan=True))
    # Collision() default of check_nonlinear_sampling.py (finite_snapshot_rank_two, nonlinear sampling)
    for sgn in (1, -1):
        bg = le.GeodesicImage(1.6, [(24, 0.03, 0.0)], P0=0.2, g=sgn*0.55, q=0.37, ernst=True)
        records.append(evaluate(bg, f"Collision default Ernst a=1.6 k=24 eps=0.03 branch {sgn:+d}", scan=(sgn == 1)))
    # check_null_transport tuned collision
    a_nt = tuned_null_transport_a()
    bg = le.GeodesicImage(a_nt, [(4, 0.24, 0.0)], P0=0.2, g=0.55, q=0.37, ernst=True)
    records.append(evaluate(bg, "check_null_transport tuned Ernst k=4 eps=0.24", scan=False))
    # two-mode (6,13) example of rank_two.tex, phases of check_rank_two.py: w = sum amp u_k sin(k th + shift)
    a2 = 0.0017397911257597170108
    for sgn in (1, -1):
        bg = le.GeodesicImage(a2, [(6, 0.02, -math.pi/2), (13, 0.014, math.pi*math.sqrt(2) - math.pi/2)], P0=0.2,
                              g=sgn*0.55, q=0.37, ernst=True)
        records.append(evaluate(bg, f"rank_two.tex two-mode (6,13) Ernst a=1.7398e-3 branch {sgn:+d}", scan=(sgn == 1)))
    # asymmetric (1,6) equal-speed pair
    a1 = 4.00763690134753e-07
    for sgn in (1, -1):
        bg = le.GeodesicImage(a1, [(1, -0.025/j0(a1), 0.0), (6, -0.025*0.035/j0(6*a1), math.pi*math.sqrt(2)/2)],
                              P0=0.2, g=sgn*0.55, q=0.37, ernst=True)
        records.append(evaluate(bg, f"identical_velocity_different_modulus (1,6) Ernst a=4.0076e-7 branch {sgn:+d}",
                                scan=(sgn == 1)))
    # exact_inhomogeneous.tex illustrative full-metric collision b/a = e (seed) and its Ernst image
    a_e = node_first_dirichlet(math.e, 4)
    for ernst in (False, True):
        for sgn in (1, -1):
            bg = le.GeodesicImage(a_e, [(4, 0.02, 0.0)], P0=0.2, Q0=0.31, g=sgn*0.55, q=0.37, ernst=ernst)
            records.append(evaluate(bg, f"exact_inhomogeneous full-metric collision b/a=e k=4 eps=0.02 "
                                        f"{'Ernst image' if ernst else 'seed'} branch {sgn:+d}", scan=(sgn == 1)))
    # partial-record lift b/a = e^3, w = log(t/a) + eps u_4 cos 4th on the two colliding row-2 geodesics
    a_l = node_first_dirichlet(math.exp(3), 4)
    q2, g1, g2 = row2_geodesics()
    for name, g in (("g1", g1), ("g2", g2)):
        bg = le.GeodesicImage(a_l, [(4, 0.02, 0.0)], P0=0.0, Q0=0.0, g=g, q=q2, c0=1.0)
        records.append(evaluate(bg, f"exact_inhomogeneous partial-record lift b/a=e^3 {name}={g:.6f} q={q2:.6f}",
                                scan=(name == "g2")))
    out["records"] = records
    # circular loop a=1.6, winding 4, R(a)=0.32, R_t(a)=0: V = X = 0 at a and e^{-tau}|U_th| = a k sinh R
    lower = math.hypot(0.5, 1.6*4*math.sinh(0.32))/le.delta_radius(3, 0.5)
    out["circular_loop_lower_bound"] = {
        "note": "||Z||_{H^3} >= ||Z||_{L^2} = (|mean V - v*|^2 + (a k sinh R)^2)^{1/2}; minimized at v* = 1/2",
        "a_k_sinhR": 1.6*4*math.sinh(0.32), "rho_lower_bound": lower}
    # the paper's in-region family (driver of low_velocity_tail.tex), for contrast
    th = THETA
    eps, speed = 0.00025, 0.36
    P = eps*np.cos(th)
    Q = eps*np.sin(th)
    sp = le.Spectral(N)
    Z = (speed + 0*th, sp.d1(P), 0*th, np.exp(P)*sp.d1(Q))
    out["driver_in_region_family"] = le.smallness(*Z, s=3)
    out["placements_used"] = {"a_exact_inhomogeneous_b/a=e": a_e, "a_partial_record_lift_b/a=e^3": a_l,
                              "a_null_transport_tuned": a_nt, "row2": {"q": q2, "g1": g1, "g2": g2}}
    out["summary"] = [{"label": r["label"], "rho_s3": r["at_initial_node_s3"]["ratio_rho"],
                       "mean_V": r["at_initial_node_s3"]["mean_V"],
                       "best_vstar": r["at_initial_node_s3"]["best_vstar"],
                       "min_rho_later": r.get("later_slices", {}).get("min_rho"),
                       "holds": r["at_initial_node_s3"]["holds"]} for r in records]
    out["any_background_satisfies"] = any(r["at_initial_node_s3"]["holds"] for r in records) or any(
        r.get("later_slices", {}).get("min_rho", 2.0) < 1 for r in records)
    out["total_seconds"] = time.time() - t_start
    print(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
