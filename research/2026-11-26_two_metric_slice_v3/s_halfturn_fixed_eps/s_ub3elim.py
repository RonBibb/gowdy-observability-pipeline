"""Route S, wave D: feed the offline positivity decisions of s_ub3.py into s_elim3.py's input format (adds the order-3
elimination constants printed by the s_ri3b run that produced the dump).

usage: python -B s_ub3elim.py OUT_RI.json UB3.json RI3B_LOG
"""
import json
import sys


def main(out, ub, log):
    U = json.load(open(ub))
    elim = None
    for line in open(log):
        if line.startswith("{\"nu3_upper\""):
            elim = json.loads(line)
    assert elim is not None
    res = [{"s_over_eps2": r["s_over_eps2"], "mu_over_eps2": r["mu_over_eps2"], "ub_ldl_certified_pd": r["ub_ldl_certified_pd"]} for r in U["rows"]]
    json.dump({"eps": U["eps"], "K1": U["K1"], "K_r": U["K_r"], "elimination_constants": elim, "results": res,
               "source": {"ub3": ub, "log": log}}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
