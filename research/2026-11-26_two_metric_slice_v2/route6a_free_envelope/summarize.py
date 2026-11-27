"""Summarize route 6A certificate JSONs: certified intervals with exact rational endpoints, per eps_max, and a cells CSV.

Usage: python -B summarize.py out.json cells.csv file1.json [file2.json ...]
"""
import csv
import json
import sys
from fractions import Fraction


def cells_of(path):
    try:
        r = json.load(open(path))
    except (OSError, ValueError):
        print(f"skipped (empty or running): {path}", file=sys.stderr)
        return []
    eps = r.get("eps_set") or r.get("grow", {}).get("eps_max") or r.get("growrel", {}).get("eps_max")
    out = []
    for c in r.get("cells", []):
        if c.get("holds"):
            out.append(dict(file=path, eps_set=eps, lo=Fraction(c["cell"][0]), hi=Fraction(c["cell"][1]),
                            ratio=c["ratio_lower"], kappa=c["kappa_lower"], target=c["target"], K_abs=c["K_abs"],
                            zeta=c["zeta_upper"], Drest=c["Delta_rest_upper"], rhs=c["rhs_upper"],
                            fe=any("kappa_fe_lower" in s for s in c["subcells"]),
                            J=max((s.get("J", 0) for s in c["subcells"]), default=0)))
    return out


def merge(cells):
    iv = sorted((c["lo"], c["hi"]) for c in cells)
    m = []
    for lo, hi in iv:
        if m and lo <= m[-1][1]:
            m[-1] = (m[-1][0], max(m[-1][1], hi))
        else:
            m.append((lo, hi))
    return m


def main():
    outp, csvp, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    allc = []
    for f in files:
        allc += cells_of(f)
    by_eps = {}
    for c in allc:
        by_eps.setdefault(c["eps_set"], []).append(c)
    summary = {}
    for e, cs in by_eps.items():
        m = merge(cs)
        summary[e] = dict(intervals=[[str(a), str(b), float(a), float(b)] for a, b in m], n_cells=len(cs),
                          min_ratio=min(c["ratio"] for c in cs), n_free_envelope=sum(c["fe"] for c in cs))
    # a cell certified for (0, e1] is certified for every (0, e2] with e2 <= e1: effective sets per eps_max
    def emax(e):
        return Fraction(e.split(",")[1].strip(" ]"))
    for e in by_eps:
        eff = [c for c in allc if emax(c["eps_set"]) >= emax(e)]
        m = merge(eff)
        summary[e]["effective_intervals_including_larger_eps_cells"] = [[str(a), str(b), float(a), float(b)] for a, b in m]
    json.dump(summary, open(outp, "w"), indent=1)
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eps_set", "lo", "hi", "lo_float", "hi_float", "ratio_lower", "kappa_lower", "target", "K_abs", "zeta",
                    "Delta_rest", "rhs", "free_envelope", "J", "file"])
        for c in sorted(allc, key=lambda c: (c["eps_set"], c["lo"])):
            w.writerow([c["eps_set"], str(c["lo"]), str(c["hi"]), f"{float(c['lo']):.12f}", f"{float(c['hi']):.12f}",
                        f"{c['ratio']:.6g}", f"{c['kappa']:.6g}", f"{c['target']:.6g}", " ".join(map(str, c["K_abs"])),
                        f"{c['zeta']:.5g}", f"{c['Drest']:.5g}", f"{c['rhs']:.5g}", c["fe"], c["J"], c["file"]])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
