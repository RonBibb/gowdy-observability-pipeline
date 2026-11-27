"""E1/E2: compare the independent evaluator with check_low_velocity_tail.py's committed JSON.

Same initial family as the driver (tail l.227-235; driver l.23-29), recomputed with lowvel_eval.py:
P = eps cos th, Q = eps sin th, V = 0.36 + c cos 2th, X = c sin 3th at t = a = 1 (tau0 = 0), lambda anchored to
zero at th = 0. Usage: python -B validate_driver.py <committed_json> [quick]
"""
import json
import math
import sys
import time

import numpy as np

import lowvel_eval as le

SPEED, EPS, A_START = 0.36, 0.00025, 1.0
PERTS = (3e-5, 1.5e-5, 7.5e-6)
ORDERS = le.theorem_orders(3)          # (2, 2, 3, 2, 1) as in the driver
DEPTHS = [0., 4., 8., 12., 16., 20., 24., 28., 32., 36., 40., 44., 48.]
DELAYS = (0.02, math.pi/12)


def initial(n, c):
    th = 2*np.pi*np.arange(n)/n
    P = EPS*np.cos(th)
    Q = EPS*np.sin(th)
    V = SPEED + c*np.cos(2*th)
    X = c*np.sin(3*th)
    return P, V, Q, np.exp(-P)*X


def direction(n):
    th = 2*np.pi*np.arange(n)/n
    P = EPS*np.cos(th)
    return 0*th, np.cos(2*th), 0*th, np.exp(-P)*np.sin(3*th)


def norms5(fields):
    return [le.hs_norm(np.asarray(f, dtype=float), o) for f, o in zip(fields, ORDERS)]


def observe(solver, n, c):
    P, Pt, Q, Qt = initial(n, c)
    y0, _ = le.initial_state(solver.sp, P, Pt, Q, Qt)
    taus = [-math.log(A_START + d) for d in DELAYS]
    states, err = solver.evolve(0.0, y0, taus)
    phys = [solver.to_physical(st, tau) for st, tau in zip(states, taus)]
    return np.stack([np.stack((st[0], st[2])) for st in phys]), err


def relative(a, b):
    return abs(a - b)/abs(b) if b != 0 else abs(a - b)


def main():
    committed = json.load(open(sys.argv[1]))
    n = int(sys.argv[2])
    dtype = {"f64": np.float64, "ld": np.longdouble}[sys.argv[3]]
    quick = not (len(sys.argv) > 4 and sys.argv[4] == "refine")
    report = {"settings": {"speed": SPEED, "eps": EPS, "perturbations": PERTS, "depths": DEPTHS,
                           "orders": ORDERS, "n": n, "dtype": sys.argv[3],
                           "integrator": "fixed-step GBS, nseq 2..16, h_max 0.5, cfl 1.0, residual speed 0.36",
                           "dealiasing": "|k| <= n//3 projection of right-hand sides and state"}}
    t_start = time.time()
    solver = le.TauSolver(n, real_dtype=dtype, c=SPEED)
    ref = le.run_limits(solver, 0.0, *initial(n, 0.0), DEPTHS, direction=direction(n))
    d28 = DEPTHS.index(28.)
    d48 = DEPTHS.index(48.)
    sm = le.smallness(*ref["initial_Z"], s=3)
    Z0 = ref["initial_Z"]
    report["reference"] = {
        "analytic_H3_radius": le.delta_radius(3, SPEED),
        "initial_H3_distance_to_vertical": le.hs_norm(np.stack((Z0[0] - SPEED, Z0[1], Z0[2], Z0[3])), 3),
        "smallness_with_optimal_vstar": sm,
        "momentum_defect": abs(ref["momentum_defect"]),
        "gbs_step_error": ref["gbs_max_relative_step_error"],
        "limiting_momentum_identity_H1_error_depth48": le.momentum_identity_error(solver.sp, ref["base"][d48]),
        "tail_convergence": {f"{DEPTHS[i]}_vs_48": norms5(ref["base"][i] - ref["base"][d48])
                             for i in range(len(DEPTHS) - 1)},
    }
    # energy inequality of tail eq. (low-velocity-energy) along the reference: ||Z(tau)||_{H^3} non-increasing
    sp = solver.sp
    y0, _ = le.initial_state(sp, *initial(n, 0.0))
    states, _ = solver.evolve(0.0, y0, DEPTHS[1:])
    states = [solver.to_physical(st, r) for st, r in zip(states, DEPTHS[1:])]
    znorms = [le.hs_norm(np.stack((Z0[0] - SPEED, Z0[1], Z0[2], Z0[3])), 3)]
    for st, r in zip(states, DEPTHS[1:]):
        Z, _ = le.Z_fields(sp, st, r)
        znorms.append(le.hs_norm(np.stack((Z[0] - SPEED, Z[1], Z[2], Z[3])), 3))
    report["reference"]["H3_Z_norm_along_depths"] = znorms
    report["reference"]["max_normalized_H3_state_increase"] = max(znorms)/znorms[0] - 1.0

    # nonlinear perturbations
    obs_ref, obs_err = observe(solver, n, 0.0)
    comparisons = []
    for c, row in zip(PERTS, committed["perturbation_comparisons"]):
        run = le.run_limits(solver, 0.0, *initial(n, c), DEPTHS)
        diff28 = norms5(run["base"][d28] - ref["base"][d28])
        diff48 = norms5(run["base"][d48] - ref["base"][d48])
        lin48 = norms5(c*ref["response"][d48])
        obs, _ = observe(solver, n, c)
        obs_diff = le.hs_norm(obs - obs_ref, 4)
        Zc = run["initial_Z"]
        dist = le.hs_norm(np.stack((Zc[0] - SPEED, Zc[1], Zc[2], Zc[3])), 3)
        comparisons.append({
            "perturbation": c,
            "mine_depth28": diff28, "mine_depth48": diff48, "linear_response_times_c_depth48": lin48,
            "committed": row["asymptotic_differences"],
            "rel_err_depth28_vs_committed": [relative(m, x) for m, x in zip(diff28, row["asymptotic_differences"])],
            "rel_err_depth48_vs_committed": [relative(m, x) for m, x in zip(diff48, row["asymptotic_differences"])],
            "rel_err_linear_vs_nonlinear48": [relative(lv, m) for lv, m in zip(lin48, diff48)],
            "observation_H4_mine": obs_diff, "observation_H4_committed": row["two_later_snapshot_H4_difference"],
            "observation_rel_err": relative(obs_diff, row["two_later_snapshot_H4_difference"]),
            "initial_H3_distance_mine": dist, "initial_H3_distance_committed": row["initial_H3_distance_to_vertical"],
            "initial_H3_rel_err": relative(dist, row["initial_H3_distance_to_vertical"]),
            "largest_output_over_input_mine": max(diff28)/obs_diff,
            "largest_output_over_input_committed": row["largest_individual_output_over_input_ratio"]})
    report["perturbations"] = comparisons

    # complex step against symmetric finite differences of my own nonlinear map
    h = 1e-6
    plus = le.run_limits(solver, 0.0, *initial(n, h), [48.])["base"][0]
    minus = le.run_limits(solver, 0.0, *initial(n, -h), [48.])["base"][0]
    fd = (plus - minus)/(2*h)
    cs = ref["response"][d48]
    report["tangent_vs_fd"] = {"step": h, "rel_err_by_field": [
        float(np.max(np.abs(np.asarray(f - c, dtype=float)))/max(float(np.max(np.abs(np.asarray(c, dtype=float)))), 1e-300))
        for f, c in zip(fd, cs)]}
    report["linear_response_norms_depth48"] = norms5(cs)
    report["timing_float64_s"] = time.time() - t_start

    if not quick:
        # resolution and precision refinement of the reference limits and response
        refinements = {}
        for n2, dtype2, label in ((128, np.longdouble, "n128_longdouble"), (192, np.float64, "n192_f64"),
                                  (288, np.float64, "n288_f64")):
            t1 = time.time()
            s2 = le.TauSolver(n2, real_dtype=dtype2, c=SPEED)
            r2 = le.run_limits(s2, 0.0, *initial(n2, 0.0), [28., 48.], direction=direction(n2))
            step = n2//96 if n2 >= 96 else 1
            # compare on the common 96-point subgrid
            def sub(arr, m):
                arr = np.asarray(arr, dtype=float)
                return arr[..., ::m//32]   # common 32-point subgrid of 96, 128, 192, 288
            base_ref = sub(ref["base"][d48], n)
            resp_ref = sub(ref["response"][d48], n)
            base_2 = sub(np.asarray(r2["base"][1], dtype=float), n2)
            resp_2 = sub(np.asarray(r2["response"][1], dtype=float), n2)
            refinements[label] = {
                "max_abs_base_diff_by_field": [float(np.max(np.abs(x - y))) for x, y in zip(base_2, base_ref)],
                "max_abs_response_diff_by_field": [float(np.max(np.abs(x - y))) for x, y in zip(resp_2, resp_ref)],
                        "momentum_identity_H1": le.momentum_identity_error(s2.sp, r2["base"][1]),
                "seconds": time.time() - t1}
        # step-size refinement: halve the maximal macro step and the CFL number
        t1 = time.time()
        s3 = le.TauSolver(n, real_dtype=dtype, h_max=0.25, cfl=0.5, c=SPEED)
        r3 = le.run_limits(s3, 0.0, *initial(n, 0.0), [48.], direction=direction(n))
        refinements["half_step_f64"] = {
            "max_abs_base_diff_by_field": [float(np.max(np.abs(np.asarray(x - y, dtype=float))))
                                           for x, y in zip(r3["base"][0], ref["base"][d48])],
            "max_abs_response_diff_by_field": [float(np.max(np.abs(np.asarray(x - y, dtype=float))))
                                               for x, y in zip(r3["response"][0], ref["response"][d48])],
            "seconds": time.time() - t1}
        report["refinements"] = refinements

    # verdicts against the pre-registered E1/E2 thresholds
    worst28 = max(max(c["rel_err_depth28_vs_committed"]) for c in comparisons)
    worst48 = max(max(c["rel_err_depth48_vs_committed"]) for c in comparisons)
    worst_obs = max(c["observation_rel_err"] for c in comparisons)
    worst_init = max(c["initial_H3_rel_err"] for c in comparisons)
    report["verdict"] = {
        "E1_worst_rel_err_asymptotic_depth28": worst28,
        "E1_worst_rel_err_asymptotic_depth48": worst48,
        "E1_worst_rel_err_observation_H4": worst_obs,
        "E1_worst_rel_err_initial_H3": worst_init,
        "E1_reference_initial_H3_rel_err": relative(report["reference"]["initial_H3_distance_to_vertical"],
                                                    committed["reference_solution"]["initial_H3_distance_to_vertical"]),
        "E1_radius_abs_err": abs(report["reference"]["analytic_H3_radius"] - committed["analytic_H3_radius"]),
        "E1_momentum_identity_H1": report["reference"]["limiting_momentum_identity_H1_error_depth48"],
        "E1_support": bool(worst28 <= 1e-7 and worst_obs <= 1e-8 and worst_init <= 1e-12
                           and report["reference"]["limiting_momentum_identity_H1_error_depth48"] <= 1e-10),
        "E2_tangent_vs_fd_worst": max(report["tangent_vs_fd"]["rel_err_by_field"]),
        "E2_linear_vs_committed_worst": max(
            relative(lv, x) for c in comparisons for lv, x in zip(c["linear_response_times_c_depth48"], c["committed"])),
    }
    report["verdict"]["E2_support"] = bool(report["verdict"]["E2_tangent_vs_fd_worst"] <= 1e-6
                                           and report["verdict"]["E2_linear_vs_committed_worst"] <= 1e-4)
    print(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
