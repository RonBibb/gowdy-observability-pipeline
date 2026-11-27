"""Route S: the 16:00Z referee checkpoint for S-a (proved bound plus per-mode numerical evidence), as one JSON file.

usage: python -B s_checkpoint.py OUT.json
"""
import hashlib
import json
import sys

FILES = {"bound": "evidence/s_a_bound.json", "fullgrid": "evidence/modes_fullgrid_J16.json",
         "carriers": "evidence/modes_carriers.json"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(out):
    B = json.load(open(FILES["bound"]))
    rows = {}
    for r in B["rows"]:
        rows[f"s{r['s']}_eps0_{r['eps0']}"] = {"M_upper": r["M_upper"], "bootstrap_closed": r["bootstrap_closed"],
                                               "N_P(c)": r["NP_c"], "N_Q(c)": r["NQ_c"],
                                               "bootstrap_bound_B": r["bootstrap_bound"],
                                               "gronwall_exponent_Y": r["gronwall_exponent_Y"],
                                               "channel_norm_upper": r["channel_norms"]}
    per_mode = []
    for key in ("fullgrid", "carriers"):
        D = json.load(open(FILES[key]))
        for c in D["cases"]:
            for r in c["per_eps"]:
                cols = [x for x in r["columns"] if x["interior"]]
                per_mode.append({"source": key, "kappa": c["kappa"], "eps": r["eps"],
                                 "inputs_interior": [x["input"] for x in cols],
                                 "col_norm0_over_eps3": [round(x["col_norm0_over_eps3"], 7) for x in cols],
                                 "col_norm3_over_eps3": [round(x["col_norm3_over_eps3"], 7) for x in cols],
                                 "max_col_norm0_over_eps3": r["max_col_norm0_over_eps3"],
                                 "max_col_norm3_over_eps3": r["max_col_norm3_over_eps3"],
                                 "window_opnorm0_over_eps3": r["window_opnorm0_over_eps3"],
                                 "window_opnorm3_over_eps3": r["window_opnorm3_over_eps3"],
                                 "max_entry_over_eps3_by_channel": r["max_entry_over_eps3"]})
    obs0 = max(x["window_opnorm0_over_eps3"] for x in per_mode)
    obs3 = max(x["window_opnorm3_over_eps3"] for x in per_mode)
    res = {
        "route": "S", "checkpoint": "S-a for the referee",
        "claim": ("For 0 < eps <= eps0, ||R(eps) - R0 - eps R1 - eps^2 R2|| <= M eps^3 in the operator norm, uniformly in "
                  "frequency (an operator-norm bound on all of L2, resp. H^3), with R0, R1, R2 route 6B's expansion "
                  "coefficients at d = pi/2 (shown to be the exact Taylor coefficients)."),
        "label": "proved (energy estimates; constants in outward-rounded interval arithmetic, mpmath.iv, s_bound.py)",
        "M": {"order0_eps0_1e-3": rows["s0_eps0_1e-3"]["M_upper"], "order0_eps0_3e-4": rows["s0_eps0_3e-4"]["M_upper"],
              "order0_eps0_1e-4": rows["s0_eps0_1e-4"]["M_upper"], "order3_eps0_3e-4": rows["s3_eps0_3e-4"]["M_upper"],
              "order3_eps0_1e-4": rows["s3_eps0_1e-4"]["M_upper"],
              "order3_eps0_1e-3": "not claimed: the order-3 background bootstrap does not close with B = 2560",
              "order3_high_band": {f"inputs |k| >= {K1}, eps0 = {e}": rows[f"s3_highband_K1_{K1}_eps0_{e}"]["M_upper"]
                                   for K1 in (32, 64, 128, 256) for e in ("1e-3", "3e-4", "1e-4")}},
        "norms": {"order0": "velocity L2; OP, OQ in H^1; Rc, Ra in L2; Lc scalar (wave 4 / 6B)",
                  "order3": "velocity H^3; OP, OQ in H^4; Rc, Ra in H^3; Lc scalar (T1)"},
        "bound_details": rows,
        "per_mode_evidence": {
            "label": "numerically observed (full tangent map, route 3-4 r1_tangent.py, minus 6B's expansion, column by column)",
            "observed_max_window_opnorm_over_eps3": {"order0": obs0, "order3": obs3},
            "referee_correction": ("these window values are finite-section values (three interior columns of a nine-input window); "
                                   "the operator norm of R3 is the period-4 block-symbol norm 3.1325 at order 0 (3.13256 at order 3, "
                                   "k0 = 1024), referee_wave_a/review_S.json; M is about 318x above it"),
            "observed_flat_in_k": "col norm / eps^3 = 1.74218 (order 0) for every carrier 32 ... 4096; 1.9757 on the full grid k <= 13",
            "eps3_scaling": ("remainder ratio between eps = 4e-3 and 2e-3 lies in [7.6, 8.4] on every interior column (pre-registered "
                             "window); between 2e-3 and 1e-3 it is 8.000 +- 4e-4 on every interior column except the P carrier "
                             "columns at kappa = 2048 and 4096 (6.55, 4.58), whose eps = 1e-3 remainders (1.9e-10, 2.8e-10) are "
                             "within 3x of the integration floor there (~1e-10): floor-limited by the pre-registered rule"),
            "rows": per_mode},
        "how_to_check": [
            "Independent check of the proof: DERIVATION_S.md sections 2-4; every inequality is listed with its source line in s_bound.py.",
            "Independent per-mode check: any full tangent map at eps = 1e-3, 2e-3 minus R0 + eps R1 + eps^2 R2; column norms / eps^3 must be <= M and should be ~1.7-2.0 (order 0).",
            "Commands: RUN.md (s_bound.py: 2 s; s_modes.py: about 20 min for all carriers)."],
        "inputs_sha256": {k: sha(v) for k, v in FILES.items()},
    }
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"M": res["M"], "observed": res["per_mode_evidence"]["observed_max_window_opnorm_over_eps3"]}))


if __name__ == "__main__":
    main(sys.argv[1])
