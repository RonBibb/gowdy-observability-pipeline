"""Coordinator extension: the low-velocity smallness condition on the circular-loop class.

U_+-(t,th) = exp_{U0}(R(t)[+-cos(k th) e_P + sin(k th) e_Q]) (circular_loop_collision.tex l.10-22), k = 4, with
R_tt + R_t/t + k^2 sinh R cosh R = 0 and R_t(a) = 0. In the upper half-plane z = Q + i y (y = e^{-P}) with U0 = i (the
theorem variables are invariant under P -> P + c, Q -> e^{-c} Q + d), the Cayley isometry z = i(1+zeta)/(1-zeta) and
e_P = -y d_y, e_Q = y d_Q at i give zeta = -tanh(R/2) e^{ik th} (branch +) and tanh(R/2) e^{-ik th} (branch -).
Then V = t y_t/y, W = -t y_th/y, X = -t Q_t/y, Y = t Q_th/y.
Usage: python -B check_circular_loops.py
"""
import json
import math
import time

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

import lowvel_eval as le

N = 4096
THETA = np.linspace(0, 2*np.pi, N, endpoint=False)
K = 4


def radius(a, R0, t_end):
    """R and R_t at t_end from R(a) = R0, R_t(a) = 0, in mpmath (30 digits) and scipy DOP853."""
    if t_end == a:
        return R0, 0.0, 0.0, 0.0
    mp.mp.dps = 30
    f = mp.odefun(lambda t, y: [y[1], -y[1]/t - K**2*mp.sinh(y[0])*mp.cosh(y[0])], mp.mpf(a), [mp.mpf(R0), mp.mpf(0)])
    R, Rt = f(mp.mpf(t_end))
    sol = solve_ivp(lambda t, y: [y[1], -y[1]/t - K**2*math.sinh(y[0])*math.cosh(y[0])], (a, t_end), [R0, 0.0],
                    method="DOP853", rtol=1e-13, atol=1e-16)
    return float(R), float(Rt), abs(float(R) - sol.y[0, -1]), abs(float(Rt) - sol.y[1, -1])


def loop_fields(t, R, Rt, sign):
    T = math.tanh(R/2)
    Tt = 0.5*Rt/math.cosh(R/2)**2
    phase = np.exp(1j*K*THETA) if sign > 0 else np.exp(-1j*K*THETA)
    zeta = (-T if sign > 0 else T)*phase
    zeta_t = (-Tt if sign > 0 else Tt)*phase
    zeta_th = (1j*K if sign > 0 else -1j*K)*zeta
    dz = 2j/(1 - zeta)**2
    z = 1j*(1 + zeta)/(1 - zeta)
    zt, zth = dz*zeta_t, dz*zeta_th
    y = z.imag
    V, W, X, Y = t*zt.imag/y, -t*zth.imag/y, -t*zt.real/y, t*zth.real/y
    distance = np.arccosh(1 + np.abs(z - 1j)**2/(2*y))
    return (V, W, X, Y), distance


def main():
    t0 = time.time()
    cases = [(1.6, 0.08, 0.02), (1.6, 0.16, 0.02), (1.6, 0.32, 0.02), (4.0, 0.32, 0.76728453044051)]
    rows = []
    for a, R0, d in cases:
        for t in (a, a + d):
            R, Rt, errR, errRt = radius(a, R0, t)
            per_branch = {}
            for sign in (1, -1):
                Z, dist = loop_fields(t, R, Rt, sign)
                sm = le.smallness(*Z, s=3)
                V, W, X, Y = Z
                per_branch["+" if sign > 0 else "-"] = {
                    "smallness_s3": sm, "rho_s4": le.smallness(*Z, s=4)["ratio_rho"],
                    "check_distance_minus_|R|": float(np.max(np.abs(dist - abs(R)))),
                    "check_gradient_minus_t_k_sinh|R|": float(np.max(np.abs(np.hypot(W, Y) - t*K*math.sinh(abs(R))))),
                    "check_speed_minus_t|R_t|": float(np.max(np.abs(np.hypot(V, X) - t*abs(Rt)))),
                    "check_max_|VW+XY|": float(np.max(np.abs(V*W + X*Y)))}
            rp, rm = per_branch["+"]["smallness_s3"]["ratio_rho"], per_branch["-"]["smallness_s3"]["ratio_rho"]
            G = math.hypot(per_branch["+"]["smallness_s3"]["W_norm"], per_branch["+"]["smallness_s3"]["Y_norm"])
            rows.append({"a": a, "R_a": R0, "slice_t": t, "delay": t - a, "R": R, "R_t": Rt,
                         "R_odefun_vs_DOP853": [errR, errRt], "t_k_sinh|R|": t*K*math.sinh(abs(R)),
                         "rho": rp, "branch_rho_difference": abs(rp - rm),
                         "best_vstar": per_branch["+"]["smallness_s3"]["best_vstar"],
                         "mean_V": per_branch["+"]["smallness_s3"]["mean_V"],
                         "H3_norm_of_(W,Y)": G,
                         "H3_norms": {k: per_branch["+"]["smallness_s3"][k] for k in
                                      ("V_fluctuation_norm", "W_norm", "X_norm", "Y_norm")},
                         "rho_if_V_were_identically_zero": 16*le.A_s(3)*math.sqrt(1 + 4*G*G),
                         "branches": per_branch})
    closest = min(rows, key=lambda r: r["rho"])
    out = {"k": K, "grid": N, "16A_3": 16*le.A_s(3), "cases": rows,
           "any_inside": any(r["rho"] < 1 for r in rows),
           "closest": {k: closest[k] for k in ("a", "R_a", "slice_t", "rho", "mean_V", "best_vstar", "H3_norm_of_(W,Y)")},
           "degenerate_limit_R_to_0_at_slice_a": {
               "rho": 16*le.A_s(3),
               "reason": "V = X = 0 at the slice (R_t = 0) and (W, Y) -> 0, so ||Z|| >= |0 - v*| and rho -> 16 A_3"},
           "seconds": time.time() - t0}
    print(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
