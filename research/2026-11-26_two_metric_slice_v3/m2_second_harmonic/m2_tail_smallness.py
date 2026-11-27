"""Route M2, prediction (d): low-velocity tail smallness of the two-harmonic initial data (interval arithmetic).

usage: python -B m2_tail_smallness.py R1_COMMON_DIR OUT_JSON
At tau0 = -log a (a = 2): V = -t P_t = 1/2, W = a P_th = -a (eps sin th + 2 eta sin 2th), X = -t e^P Q_t = 0,
Y = a e^P Q_th = a e^{1/5} e^{u} g with u = eps cos th + eta cos 2th, g = eps cos th + 2 eta cos 2th.
rho_s = ||Z||_{H^s} / delta_s, Z = (V - 1/2, W, X, Y), delta_s = min(v*, 1 - v*) / (16 A_s) from route 1's
r1_common.delta_s (low_velocity_tail.tex), normalized Fourier coefficients (||cos k th||_{H^s} = <k>^s / sqrt 2).
||W||^2 is exact: a^2 (eps^2 2^s / 2 + 4 eta^2 5^s / 2). For Y: e^u g = sum_{j <= J} u^j g / j! + R_J, the partial sum
is an exact trigonometric polynomial (interval coefficients), and
||R_J||_{H^s} <= sum_{j > J} <2j+2>^s (eps+eta)^j (eps+2 eta) / j! <= T_{J+1} / (1 - 2^s (eps+eta)/(J+2)).
eta may be an interval: the enclosure then covers every eta in it. Outward-rounded mpmath.iv throughout.
Reported: rho_3 (and rho_4) at eps in {1e-4, 3e-4} for eta/eps in {0, 0.01, 0.03, 0.1, 0.3, 1}; the largest
eta_max (bisection) such that sup over [0, eta_max] of rho_3 < 1 is certified on 32 covering sub-intervals, with the
first point above it where rho_3 > 1 is certified.
"""
import json
import math
import sys
import time
from fractions import Fraction

R1_DIR = sys.argv[1]
sys.path.insert(0, R1_DIR)
from r1_common import delta_s, iv, ivq, ivstr, up, down  # noqa: E402

J = 12


def conv(a, b):
    """Product of trig polynomials given as dicts k -> interval coefficient of e^{ik th}."""
    out = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            k = ka + kb
            out[k] = out.get(k, iv.mpf(0)) + va * vb
    return out


def hs_norm2(p, s):
    tot = iv.mpf(0)
    for k, v in p.items():
        tot += (1 + iv.mpf(k) ** 2) ** s * v ** 2
    return tot


def rho(eps, eta, s, a=Fraction(2), ph=Fraction(1, 5)):
    """Enclosures of ||W||, ||Y||, ||Z|| in H^s and rho_s = ||Z|| / delta_s for eps, eta intervals (eta >= 0)."""
    a_iv = ivq(a)
    half = iv.mpf(1) / 2
    u = {1: eps * half, -1: eps * half, 2: eta * half, -2: eta * half}
    g = {1: eps * half, -1: eps * half, 2: eta, -2: eta}
    term = dict(g)
    S = dict(g)
    for j in range(1, J + 1):
        term = conv(term, u)
        term = {k: v / j for k, v in term.items()}
        for k, v in term.items():
            S[k] = S.get(k, iv.mpf(0)) + v
    Sn = iv.sqrt(hs_norm2(S, s))
    e_hi = iv.mpf(eps.b) if hasattr(eps, "b") else eps
    n_hi = iv.mpf(eta.b) if hasattr(eta, "b") else eta
    TJ1 = (1 + iv.mpf(2 * J + 4) ** 2) ** (iv.mpf(s) / 2) * (e_hi + n_hi) ** (J + 1) * (e_hi + 2 * n_hi) \
        / math.factorial(J + 1)
    rr = iv.mpf(2) ** s * (e_hi + n_hi) / (J + 2)
    assert rr.b < 1
    tail = TJ1 / (1 - rr)
    eph = iv.exp(ivq(ph))
    Yup = a_iv * eph * (Sn + tail)
    Ylo = a_iv * eph * (Sn - tail)
    W2 = a_iv ** 2 * (eps ** 2 * iv.mpf(2) ** s / 2 + 4 * eta ** 2 * iv.mpf(5) ** s / 2)
    Zup = iv.sqrt(W2 + Yup ** 2)
    Zlo = iv.sqrt(W2 + Ylo ** 2)
    dl = delta_s(s, Fraction(1, 2))
    return {"W_norm": ivstr(iv.sqrt(W2)), "Y_norm_upper": up(Yup), "Y_tail_bound": up(tail),
            "Z_norm_upper": up(Zup), "Z_norm_lower": down(Zlo), "delta": ivstr(dl),
            "rho_upper": up(Zup / dl), "rho_lower": down(Zlo / dl)}


def sup_rho(eps, eta_max, s=3, pieces=32):
    """Certified sup of rho_s over eta in [0, eta_max] (union of `pieces` interval evaluations)."""
    best = 0.0
    for i in range(pieces):
        lo = ivq(eta_max * Fraction(i, pieces))
        hi = ivq(eta_max * Fraction(i + 1, pieces))
        e = iv.mpf([lo.a, hi.b])
        best = max(best, rho(eps, e, s)["rho_upper"])
    return best


def main(out):
    t0 = time.time()
    rec = {"J": J, "iv_dps": iv.dps, "s_list": [3, 4], "points": [], "eta_max": {}}
    for eps_q in (Fraction(1, 10000), Fraction(3, 10000)):
        eps = ivq(eps_q)
        for R in (Fraction(0), Fraction(1, 100), Fraction(3, 100), Fraction(1, 10), Fraction(3, 10), Fraction(1)):
            eta = ivq(eps_q * R)
            row = {"eps": str(eps_q), "eta_over_eps": str(R), "eta": str(eps_q * R)}
            for s in (3, 4):
                row[f"s={s}"] = rho(eps, eta, s)
            row["passes_s3"] = bool(row["s=3"]["rho_upper"] < 1)
            row["fails_s3_certified"] = bool(row["s=3"]["rho_lower"] > 1)
            rec["points"].append(row)
        # bisection on eta_max / eps in [0, 1] with exact rationals (resolution 1/4096)
        lo, hi = Fraction(0), Fraction(1)
        for _ in range(12):
            mid = (lo + hi) / 2
            if sup_rho(eps, eps_q * mid) < 1:
                lo = mid
            else:
                hi = mid
        lower_at_hi = rho(eps, ivq(eps_q * hi), 3)["rho_lower"]
        rec["eta_max"][str(eps_q)] = {
            "eta_max_over_eps_certified": str(lo), "eta_max_certified": float(eps_q * lo),
            "sup_rho3_on_0_eta_max": sup_rho(eps, eps_q * lo),
            "first_failure_over_eps": str(hi), "rho3_lower_at_first_failure": lower_at_hi,
            "failure_certified": bool(lower_at_hi > 1),
            "note": "sup over [0, eta_max] certified on 32 covering eta-intervals; eps fixed at the stated rational"}
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps({"eta_max": rec["eta_max"],
                      "points": [(p["eps"], p["eta_over_eps"], p["s=3"]["rho_upper"], p["s=3"]["rho_lower"])
                                 for p in rec["points"]], "wall_s": rec["wall_s"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[2])
