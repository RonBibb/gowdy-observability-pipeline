"""Route H2: cover a range of ratios lam = eta/eps by lambda-interval cells on one delay cell (interval-certified).

usage: python -B h2_lam_cover.py EPS_MAX L_START L_STOP W0 WMIN NSUB d1:d2 [--goal=G] > out.json
Each lambda-cell [l, l + w] is one call of h2_cert.cell with LAM = l:l+w (every enclosure taken over the lambda interval
as well as over eps in (0, EPS_MAX] and d in [d1, d2]); a failing lambda-cell is halved until its width is below WMIN.
Reported: the merged certified lambda-intervals, each lambda-cell's ratio and kappa_D lower bounds, and the failures.
"""
import json
import os
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h2_cert as H  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    goal = None
    for a in sys.argv[1:]:
        if a.startswith("--goal="):
            goal = Fraction(a.split("=", 1)[1])
    em = Fraction(args[0])
    l0, l1, w0, wmin = (Fraction(x) for x in args[1:5])
    nsub = int(args[5])
    d1, d2 = (Fraction(x) for x in args[6].split(":"))
    t0 = time.time()
    queue, x = [], l0
    while x < l1:
        queue.append((x, min(x + w0, l1)))
        x += w0
    good, bad, cells = [], [], []
    while queue:
        a, b = queue.pop(0)
        try:
            r = H.cell(d1, d2, nsub, em, (a, b), True, goal)
            ok = r["holds"]
        except AssertionError as exc:
            r, ok = {"error": str(exc)}, False
        rec = {"lam": [str(a), str(b)], "holds": ok, "ratio_lower": r.get("ratio_lower"),
               "kappa_D_lower": r.get("kappa_D_lower"), "wall_seconds": r.get("wall_seconds")}
        if not ok and "kappa_info" in r:
            rec["fail"] = {k: v for k, v in r["kappa_info"].items() if k in ("fail_sub", "fail_box", "kappa_lower", "rho")}
        cells.append(rec)
        print(json.dumps(rec), file=sys.stderr, flush=True)
        if ok:
            good.append((a, b))
        elif b - a > wmin:
            m = (a + b) / 2
            queue[0:0] = [(a, m), (m, b)]
        else:
            bad.append((a, b))
    good.sort()
    merged = []
    for a, b in good:
        if merged and merged[-1][1] == a:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    meta = dict(H._meta(em, (l0, l1), dict(nsub=nsub, split0=True, n0=H.N0, goal=str(goal))), cover="lambda")
    print(json.dumps(dict(meta=meta, delay_cell=[str(d1), str(d2)], eps_set=f"(0, {em}]",
                          lam_range=[str(l0), str(l1)], w0=str(w0), wmin=str(wmin),
                          certified_lambda_intervals=[[str(a), str(b), float(a), float(b)] for a, b in merged],
                          uncertified=[[str(a), str(b), float(a), float(b)] for a, b in sorted(bad)],
                          cells=cells, wall_seconds=time.time() - t0), indent=1))


if __name__ == "__main__":
    main()
