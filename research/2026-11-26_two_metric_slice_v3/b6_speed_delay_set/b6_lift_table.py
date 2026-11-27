#!/usr/bin/env python3
"""Route B6: first-order lift of every exact eps = 0 kernel with k <= KMAX in (0.04, 2.96) (numerically observed).

usage: python -B b6_lift_table.py zeros_k_le_16.csv OUT.json OUT.csv
For the kernel mode e_k = (cos k th, 0) at d* (u_k(2 + d*) = 0), the order-eps readings that no O(eps) admixture of modes
k +- 1 can cancel are
  - the initial gradient dlambda_th(2) = 4 eps e_k sin th = 2 eps (sin(k+1)th - sin(k-1)th), in H^3;
  - the terminal-gradient mismatch 2 dV(c) P_th(c) = eps c u_k'(c) p_1(c) (sin(k+1)th - sin(k-1)th) in dlambda_th(c), of
    which only the part orthogonal to the eps = 0 pattern (dP, dlambda_th) = u_j (cos j th, -j sin j th) of mode j = k +- 1
    survives: |m| <j>^4 / sqrt(2 (<j>^2 + j^2)) per mode;
p_1(t) = pi [J1(2) Y0(t) - Y1(2) J0(t)] is the background's first harmonic (p_1(2) = 1, p_1'(2) = 0). Then
  L*_k = (2 |J0(2k)| / <k>) / sqrt(lam2^2 + res^2)   (per unit H^3, so eps C_v(d*, eps) -> L*_k),
  FWHM = 2 sqrt(3) A_k eps / L*_k,  peak = L*_k / eps.
Flag: min_j |u_j(c*)| for j = k +- 1 (the cancellation assumes these readings are not small).
"""
import csv
import json
import math
import sys

from scipy.special import j0, j1, y0, y1


def br(j):
    return math.sqrt(1 + j * j)


def lift(k, ds):
    c = 2 + ds
    p1 = math.pi * (j1(2) * y0(c) - y1(2) * j0(c))
    ud = math.pi * k * (-j0(2 * k) * y1(k * c) + y0(2 * k) * j1(k * c))
    nk = br(k) ** 3 / math.sqrt(2)
    modes = [j for j in (k - 1, k + 1) if j >= 1]
    lam2 = 2 * math.sqrt(sum(br(j) ** 6 for j in modes) / 2) / nk
    m = c * ud * p1
    res = abs(m) * math.sqrt(sum(br(j) ** 8 / (br(j) ** 2 + j * j) / 2 for j in modes)) / nk
    sp = 2 * abs(j0(2 * k)) / br(k)
    L = sp / math.sqrt(lam2 ** 2 + res ** 2)
    uj = [abs(math.pi * (j0(2 * j) * y0(j * c) - y0(2 * j) * j0(j * c))) for j in modes]
    return {"lam2": lam2, "res": res, "speed": sp, "Lstar": L, "p1": p1, "u_prime": ud, "min_u_neighbour": min(uj)}


def main(zcsv, outj, outc):
    rows = []
    for r in csv.DictReader(open(zcsv)):
        if r["in_window_0.04_2.96"] != "True":
            continue
        k, n, ds, A = int(r["k"]), int(r["n"]), float(r["d_star"]), float(r["A_k"])
        x = lift(k, ds)
        x.update({"k": k, "n": n, "d_star": ds, "A_k": A, "FWHM_over_eps": 2 * math.sqrt(3) * A / x["Lstar"],
                  "peak_at_eps_1e-4": x["Lstar"] / 1e-4})
        rows.append(x)
    rows.sort(key=lambda r: -r["Lstar"])
    json.dump({"doc": __doc__.split("\n\n")[0], "rows": rows}, open(outj, "w"), indent=1)
    keys = ["k", "n", "d_star", "Lstar", "A_k", "FWHM_over_eps", "peak_at_eps_1e-4", "speed", "lam2", "res", "min_u_neighbour"]
    with open(outc, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([r[q] if isinstance(r[q], int) else f"{r[q]:.6g}" for q in keys])
    for r in rows[:12]:
        print({q: (round(r[q], 6) if isinstance(r[q], float) else r[q]) for q in keys})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
