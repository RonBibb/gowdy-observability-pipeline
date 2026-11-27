"""Delay scan and secondary configurations with the near-vertical certificate (route 1, v2).

Each row is a separate interval certificate at one delay (a scan covers only its sample delays).
Also records a certified failure test of the sufficient inequality: at t = a and th = 0 the data are exact,
V = v*, W = 0, X = 0, Y = y0 = a eps K e^{P_h(a) + eps}, so ||M0(a,0)|| = (1/4 + 2 y0^2)/a^2 and D0 >= 1/(4a^2);
since s_2d >= 0, inequality (ernst-reverse) is false whenever 2(exp(d^2/(2a^2)) - 1) >= 1/sqrt2.

Usage: python -B nv_scan.py > nv_scan.json   (writes nv_scan_delay.csv as well)
"""
import csv
import json
import sys
import time
from fractions import Fraction

from nv_certificate import certify
from r1_common import iv, ivq, up


def failure_test(K, a, d):
    a_iv = ivq(a)
    D0_low = 1 / (4 * a_iv ** 2)
    rhs_low = 2 * (iv.exp(2 * d * d * D0_low) - 1)
    lhs_up = iv.sqrt(iv.mpf(1) / 2)
    return {"D0_lower_any_eps": float(D0_low.a), "rhs_lower": float(rhs_low.a), "lhs_upper": up(lhs_up),
            "sufficient_inequality_false_for_every_eps": bool(rhs_low.a > lhs_up.b)}


def row(tag, K, a, ph, em, ep, delay):
    o = certify(K, Fraction(a), Fraction(ph), Fraction(em), Fraction(ep), delay, s_list=(3,))
    if delay == "quarter":
        d = iv.pi / (4 * K)
    elif ":" in str(delay):
        lo, hi = (Fraction(x) for x in str(delay).split(":"))
        d = iv.mpf([ivq(lo).a, ivq(hi).b])
    else:
        d = ivq(Fraction(delay))
    rt = o["regular_time_uniform_eps_max"]
    sm = o["tail_smallness"]["s=3"]["eps_max"]
    return o, {"tag": tag, "K": K, "a": str(a), "P_h(a)": str(ph), "delay": "pi/(4K)" if delay == "quarter" else str(delay),
               "delay_float": float(d.mid), "eps_max": str(em),
               "s0_upper": o["leading_order"]["s0_upper"], "axis_ratio_r": o["leading_order"]["axis_ratio_r = B_c/A_c"][0],
               "s_2d_upper": rt["s_2d_upper"], "D0_upper": rt["D0_upper"], "D1_upper": rt["D1_upper"],
               "lhs_lower": rt["inequality"]["lhs_lower"], "rhs_upper": rt["inequality"]["rhs_upper"],
               "ratio_lower": rt["inequality"]["ratio_lower"], "T1_pass": rt["inequality"]["holds"],
               "min_U_over_eps_lower": rt["min_abs_U_theta_c_over_eps_lower"], "eps_times_C_lam_upper": rt["eps_times_C_lam"],
               "Z_H3_upper_at_eps_max": sm["Z_norm_upper"], "rho_tail_upper_at_eps_max": sm["rho_upper"],
               "T2_pass_at_eps_max": sm["passes"], "failure_test": failure_test(K, Fraction(a), d)}


if __name__ == "__main__":
    t0 = time.time()
    rows, full = [], {}
    part = sys.argv[1] if len(sys.argv) > 1 else "points"
    if part == "points":
        delays = ["1/20", "1/10", "1/5", "3/10", "2/5", "1/2", "3/5", "7/10", "3/4", "quarter", "4/5", "9/10", "1", "11/10", "6/5"]
    elif part == "secondary":
        delays = []
    else:
        lo, hi, n = (Fraction(x) for x in part.split(","))     # cover [lo, hi] with n closed subintervals
        w = (hi - lo) / n
        delays = [f"{lo + i * w}:{lo + (i + 1) * w}" for i in range(int(n))]
    for dl in delays:
        o, r = row("K1_a2_delay_scan", 1, "2", "1/5", "3/10000", "1/10000", dl)
        rows.append(r)
        full[f"K1_a2_d={dl}"] = o
        print(json.dumps(r), file=sys.stderr)
    for tag, K, a, ph, em, ep in () if part != "secondary" else (("K1_a1p5", 1, "3/2", "1/4", "4/10000", "1/10000"),
                                  ("K1_a3", 1, "3", "3/20", "2/10000", "1/10000"),
                                  ("K2_a1", 2, "1", "1/5", "8/100000", "2/100000"),
                                  ("K1_a1", 1, "1", "7/20", "5/10000", "1/10000")):
        try:
            o, r = row(tag, K, a, ph, em, ep, "quarter")
        except AssertionError as exc:
            r = {"tag": tag, "K": K, "a": a, "error": str(exc)}
            o = None
        rows.append(r)
        full[tag] = o
        print(json.dumps(r), file=sys.stderr)
    with open(f"nv_scan_{part.replace(',', '_').replace('/', 'o')}.csv", "w", newline="") as fh:
        keys = [k for k in rows[0].keys() if k != "failure_test"] + ["certified_failure"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            if "error" in r:
                continue
            rr = dict(r)
            rr["certified_failure"] = r["failure_test"]["sufficient_inequality_false_for_every_eps"]
            w.writerow(rr)
    print(json.dumps({"rows": rows, "full": full, "wall_seconds": time.time() - t0}, indent=1))
