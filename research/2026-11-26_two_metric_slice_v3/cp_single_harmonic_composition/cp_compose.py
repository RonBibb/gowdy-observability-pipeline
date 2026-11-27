"""Route CP: the s = 3 five-field composition at the exact single-harmonic half turn, as a function of b_3.

Inputs: out/cp_radius.json (Phi_3* and r_cap per amplitude), out/cp_tail.json (rho_3, tail radius), TC's tail constants
at lam = 0 (`tc_tail_constant/out/tc_constants.json`, v2_quarter_turn_byproduct; C_tail does not depend on d), and b_3.
b_3 must be a lower bound of ||DO_D(f_bg) h||_{R_D} / ||h||_{H^3} in C1W's order-3 R_D norm. That norm is
||(p, e^{P_bg(c)} q)||_{H^4} + ||l||_{H^3} + ||l_a||_{H^3}; a root-sum-square or row-subset bound is dominated by it,
as in RS's order-1 addendum. For every amplitude separately:
    r_3(b_3) >= min(r_cap, b_3 / (2 Phi_3*)),
    K(b_3)   <= 2a/b_3 + pi/sqrt3 + sqrt2 = 4/b_3 + 3.228013,
    ||Delta(v, p, q, lambda_inf, Pi_inf)||_X <= C_tail [K(b_3) ||Delta O||_{R_D} + |Delta lambda(2,0)|] on the ball
    ||h||_{H^3} <= r_3(b_3) in H_c, provided r_3 < tail radius delta_3 (1 - rho_3^2)^{1/2}/a.
Upper bounds are rounded up and lower bounds down.

usage: python -B cp_compose.py [EPS=BETA[@LABEL] ...] > out/cp_composition.json   (b_3 = BETA eps^2; default grid of
BETA; LABEL, if given, is stored as the row's source)
"""
import json
import math
import os
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
TC = os.path.join(HERE, "..", "tc_tail_constant", "out", "tc_constants.json")
KL_UP = Fraction(3228013, 1000000)            # pi/sqrt3 + sqrt2 = 3.2280129266..., rounded up


def fmt(fr, mode, sig=7):
    rnd = ROUND_CEILING if mode == "up" else ROUND_FLOOR
    fr = Fraction(fr)
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 80, rnd
        d = Decimal(fr.numerator) / Decimal(fr.denominator)
        e = d.adjusted()
        q = d.scaleb(-e).quantize(Decimal(1).scaleb(-(sig - 1)), rounding=rnd)
        if q >= 10:
            q, e = (q / 10).quantize(Decimal(1).scaleb(-(sig - 1)), rounding=rnd), e + 1
    return f"{q}e{e:+03d}"


def main(args):
    rad = {r["eps"]: r for r in json.load(open(os.path.join(HERE, "out", "cp_radius.json")))["rows"]}
    tail = {r["eps"]: r for r in json.load(open(os.path.join(HERE, "out", "cp_tail.json")))["rows"]}
    tc = {r["evaluation_amplitude"]: r for r in json.load(open(TC))["v2_quarter_turn_byproduct"]}
    req = {}
    for a in args:
        e, b = a.split("=")
        b, _, label = b.partition("@")
        req.setdefault(e, []).append((Fraction(b), label))
    out = dict(method=__doc__.split("\n\n")[1], rows=[])
    for e in ("3/10000", "1/10000"):
        eps = Fraction(e)
        R, T = rad[e], tail[e]
        Phi = Fraction(R["Phi3_star_upper"])            # an upper bound (float rounded up)
        rcap = Fraction(R["r_cap"])
        Ct_sum, Ct_l2 = Fraction(tc[e]["C_tail_sum"]), Fraction(tc[e]["C_tail_l2"])
        rt = Fraction(T["tail_radius_lower"])
        betas = req.get(e, [(Fraction(v), "") for v in ("1/2", "1", "2", "3", "41635/10000")])
        rows = []
        for beta, label in betas:
            b3 = beta * eps ** 2
            r3 = min(rcap, b3 / (2 * Phi))
            K = 4 / b3 + KL_UP
            rows.append(dict(b3_over_eps2=str(beta), b3=fmt(b3, "down"), r3_lower=fmt(r3, "down"),
                             K_upper=fmt(K, "up"), C_tail_K_sum_upper=fmt(Ct_sum * K, "up"),
                             C_tail_K_l2_upper=fmt(Ct_l2 * K, "up"), tail_radius_lower=fmt(rt, "down"),
                             binding="nonlinear radius" if r3 < rt else "tail radius"))
            if label:
                rows[-1]["source"] = label
        out["rows"].append(dict(
            eps=e, Phi3_star_upper=fmt(Phi, "up"), r_cap=str(rcap),
            r3_formula=f"r_3(b_3) >= min({rcap}, b_3 / {fmt(2 * Phi, 'up')})",
            K_formula="K(b_3) <= 4/b_3 + 3.228013",
            five_field_formula=(f"C_tail K(b_3) <= {fmt(Ct_sum, 'up')} (4/b_3 + 3.228013) (sum norm X); "
                                f"<= {fmt(Ct_l2, 'up')} (4/b_3 + 3.228013) (l2 product norm)"),
            rho3_upper=T["rho3_upper"], tail_radius_lower=fmt(rt, "down"),
            no_threshold=(f"every certified b_3 > 0 composes: the tail side binds only if b_3 >= 2 Phi_3* x tail radius = "
                          f"{fmt(2 * Phi * rt, 'up')}, far above any order-3 floor of size eps^2 = {fmt(eps ** 2, 'up')}"),
            table=rows))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
