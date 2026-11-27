"""Supplementary adverse placement: accumulated rotation pi/2 (single-ray half-turn of W_d = Rot(-2W) = -I).

Prediction from the principal model: W_d = -I, so the orbit difference (I - U_d) vanishes on both polarizations at
k d = pi/2 mod pi; the terminal metric direction B = Rot(-W) s_c e_Phi = s_c e_R is radial while the initial metric
direction U_theta(a) = s_a e_Phi is angular.  Orbit + terminal metric (one full terminal metric and an anchor)
should therefore lose the angular direction with gain ~ |cos(kd)|, and adding the initial metric gradient should
restore a floor.  Same family as the paper's adverse control: a=4, k0=4, R(a)=0.32, R_t(a)=0.
"""
import json
import math
import platform
import sys
import time

import mpmath as mp

import frame_mp as fm

A, K0, R0 = "4.0", 4, "0.32"


def find_delay(target):
    d = target / (K0 * mp.cosh(mp.mpf(R0)))
    for _ in range(30):
        bg = fm.background(A, d, K0, R0, macro=60, depth=12)
        step = (bg["W"] - target) / (K0 * mp.cosh(bg["R"]))
        d -= step
        if abs(step) < mp.mpf(10) ** (-(mp.mp.dps - 5)):
            break
    return d, fm.background(A, d, K0, R0, macro=120, depth=12)


if __name__ == "__main__":
    mp.mp.dps = 30
    t0 = time.time()
    d, bg = find_delay(mp.pi / 2)
    out = {"platform": platform.platform(), "a": A, "k0": K0, "R_a": R0, "delay_half_pi": mp.nstr(d, 20),
           "W": mp.nstr(bg["W"], 20), "terminal_R": mp.nstr(bg["R"], 15), "probes": []}
    for left, right in ((64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048)):
        k = min(range(left, right), key=lambda kk: abs(mp.cos(kk * d)))
        macro = int(math.ceil(float(k) * float(d) * 0.7)) + 6
        res = fm.forward_transfer(A, d, k, K0, R0, macro=macro, depth=10)
        obs = fm.observation_matrices(res, A, k, K0, initial_row_R0=R0)
        s_term = fm.sv2(obs["full"])
        v_term = fm.min_right_vector(obs["full"])
        s_both = fm.sv2(obs["both_full_metrics"])
        out["probes"].append({
            "k": k, "|cos(kd)|": mp.nstr(abs(mp.cos(k * d)), 8),
            "orbit_plus_terminal_metric_gain": mp.nstr(s_term[1], 10),
            "ratio_to_|cos(kd)|": mp.nstr(s_term[1] / abs(mp.cos(k * d)), 8),
            "weak_vector_abs_(e_R,e_Phi)": [mp.nstr(abs(v_term[0]), 8), mp.nstr(abs(v_term[1]), 8)],
            "both_full_metrics_gain": mp.nstr(s_both[1], 10),
            "orbit_only_gain": mp.nstr(fm.sv2(obs["orbit"])[1], 10)})
        print(out["probes"][-1], file=sys.stderr, flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout, indent=2)
    print()
