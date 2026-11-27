"""Route S, wave D: capped-weight (high-band) order-3 S-a constants with the wave-C sharpening (s_bound_tele.run with
K1): for inputs supported in |k| >= K1 the weight <k>^3 equals omega(k) = max(<k>, K1/2)^3 on the input side and every
order-3 reading norm is <= its omega norm, so M_H(K1), ||R1||, ||R2|| bound the order-3 remainder and coefficients on
the high band |k| >= K1 (proved, as for the original capped variant; constants interval-evaluated).

usage: python -B s_mh3.py OUT.json N K1 [K1 ...]
"""
import json
import sys
import time

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_bound_tele as SB  # noqa: E402


def main(out, N, Ks):
    t0 = time.time()
    rows = []
    for K1 in Ks:
        for e in ("3e-4", "1e-4"):
            r = SB.run(3, e, N, K1)
            rows.append({k: r[k] for k in ("s", "eps0", "N", "M_upper", "R1_norm_upper", "R2_norm_upper", "bootstrap_closed")} | {"K1": K1})
            print(json.dumps(rows[-1]), flush=True)
    json.dump({"doc": __doc__, "rows": rows, "wall_s": time.time() - t0}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]])
