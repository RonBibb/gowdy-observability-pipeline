"""Counterexample search for the speed estimate at d = pi/2: explicit high-frequency families through the full
linearization (single-input integrations of t1_maps.T1System; readings D at s = 3, speed v in H^2).

Families (unit L2 before normalization; k the carrier, w the packet width):
  L(k):        longitudinal mode f_P = cos(k th).
  Lp(k, w):    longitudinal packet at th = 0 (hides from the initial reading 4 eps f_P sin th):
               f_P = sum over th0 in {0, pi} of exp(-(th - th0)^2/(2 w^2)) cos(k th), periodized.
  M(k, w, a):  mixed packet at th = a that cancels the initial reading pointwise:
               f_P = u, f_Q = e^{-P(2)} u tan th, u = exp(-(th - a)^2/(2 w^2)) cos(k th) (+ the packet at a + pi).
  G(k, w):     transverse packet at th = +-pi/2 (the eps = 0 kernel family): f_Q = odd periodization of
               exp(-(th - pi/2)^2/(2 w^2)) sin(k th) restricted to even k.
usage: python -B t1_adversarial.py EPS OUT.json
"""
import json
import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

import t1_maps as M
from t1_apply_direction import hs


def packet(th, a, w, k, trig):
    g = np.zeros_like(th)
    for c in (a, a + math.pi):
        for s in (-2, -1, 0, 1, 2):
            g += np.exp(-((th - c + 2 * math.pi * s) ** 2) / (2 * w * w))
    return g * (np.cos(k * th) if trig == "cos" else np.sin(k * th))


def run_one(eps, name, fP, fQ, n):
    sysm = M.T1System(eps, 0, n, "E", custom=(fP[None, :], fQ[None, :], [(name, "", 0)]))
    tau_c = -math.log(M.A0 + math.pi / 2)
    sol = solve_ivp(sysm.rhs, (M.TAU0, tau_c), sysm.y0.copy(), method="DOP853", rtol=1e-12, atol=1e-14, t_eval=[tau_c])
    R = sysm.readings(tau_c, sol.y[:, -1])
    sol = solve_ivp(sysm.rhs, (M.TAU0, 40.0), sysm.y0.copy(), method="DOP853", rtol=1e-11, atol=1e-13, t_eval=[40.0])
    F = sysm.fields(40.0, sol.y[:, -1])
    co = lambda x: np.fft.rfft(x) / n
    vel3 = math.sqrt(hs(co(fP), 3) ** 2 + hs(co(fQ), 3) ** 2)
    vel2 = math.sqrt(hs(co(fP), 2) ** 2 + hs(co(fQ), 2) ** 2)
    ch = {"OP": hs(R["OP"][0], 4), "OQ": hs(R["OQ"][0], 4), "Rc": hs(R["Rc"][0], 3), "Ra": hs(R["Ra"][0], 3),
          "Lc": float(abs(R["Lc"][0]))}
    rd = math.sqrt(sum(v * v for v in ch.values()))
    dv = hs(F["v"][0], 2)
    return {"family": name, "speed_H2": dv, "readings_D_s3": rd, "ratio_v": dv / rd, "velocity_H3": vel3,
            "velocity_H2": vel2, "gain_per_H3": rd / vel3, "speed_per_H3": dv / vel3,
            "channels_over_readings": {k: v / rd for k, v in ch.items()}, "defect": float(sysm.defect[0])}


def main(eps, out):
    res = []
    for k in (2, 8, 32, 128, 256, 512):
        n = max(256, 2 * k + 160)
        th = 2 * math.pi * np.arange(n) / n
        cases = [("L", np.cos(k * th), np.zeros(n))]
        P0 = M.PH + eps * np.cos(th)
        tanm = np.where(np.abs(np.cos(th)) > 1e-6, np.tan(th), 0.0)
        for w in (0.3, 0.1):
            u = packet(th, 0.0, w, k, "cos")
            cases.append((f"Lp_w{w}", u, np.zeros(n)))
            if k % 2 == 0:
                cases.append((f"G_w{w}", np.zeros(n), packet(th, math.pi / 2, w, k, "sin")))
        for w in (0.1, 0.05):    # Gaussian tail at +-pi/2 below e^{-47}: tan th never meets the packet
            um = packet(th, 0.6, w, k, "cos")
            cases.append((f"M_w{w}_a0.6", um, np.exp(-P0) * um * tanm))
        for name, fP, fQ in cases:
            t0 = time.time()
            r = run_one(eps, name, fP, fQ, n)
            r.update({"k": k, "n": n, "eps": eps, "wall_s": time.time() - t0})
            res.append(r)
            print(json.dumps({x: (round(r[x], 6) if isinstance(r[x], float) else r[x]) for x in
                              ("family", "k", "ratio_v", "gain_per_H3", "speed_per_H3", "wall_s")}), flush=True)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2])
