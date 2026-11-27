"""Route H2C: directed rounding of the display strings and float fields (metadata only; no computation).

After Codex's note, relayed by the coordinator: a short display string of an upper bound must round up, and one of a
lower bound must round down. The strings are rebuilt from the full-precision fields in the same file, which are
directed already: U_s, the K coefficients 4 U_3 and pi/sqrt3 + sqrt2, Z_over_eps, and the exact fractions rhohat and
r_max. Float fields that were float(Fraction) of a lower bound are replaced by the largest float <= the fraction.
Each changed file gets a rounding_log entry.

usage: python -B fix_rounding.py STAMP
"""
import json
import math
import os
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
STAMP = sys.argv[1]
LOG = ("rounding fixed " + STAMP + " (metadata only): display strings of upper bounds rounded up, of lower bounds "
       "rounded down, from the full-precision directed fields; float(Fraction) lower bounds replaced by the largest "
       "float <= the fraction")
SIG = 7
# pi/sqrt3 + sqrt2 = 3.2280129260...: upper display 3.228013 (7 significant digits, rounded up)
KL_UP = "3.228013"


def dec(x):
    if isinstance(x, Fraction):
        return x
    return Fraction(x)          # exact binary value of a float


def fmt(x, mode, sig=SIG):
    """Decimal display of x with sig significant digits, rounded up (mode='up') or down (mode='down')."""
    fr = dec(x)
    rnd = ROUND_CEILING if mode == "up" else ROUND_FLOOR
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = rnd
        d = Decimal(fr.numerator) / Decimal(fr.denominator)
        e = d.adjusted()
        q = d.scaleb(-e).quantize(Decimal(1).scaleb(-(sig - 1)), rounding=rnd)
        if q >= 10:
            q, e = q / 10, e + 1
            q = q.quantize(Decimal(1).scaleb(-(sig - 1)), rounding=rnd)
    return f"{q}e{e:+03d}"


def float_down(fr):
    x = float(fr)
    if Fraction(x) > fr:
        x = math.nextafter(x, -math.inf)
    return x


def fix_family():
    p = os.path.join(OUT, "family_wide.json")
    d = json.load(open(p))
    for r in d["rows"]:
        iv_ = r["eps_interval"]
        epsq = Fraction(iv_.split(", ")[1].rstrip("]"))
        U = r["U_s"]
        r["C_family_statement"] = [f"C_{s}(eps') <= {fmt(U[s], 'up')} / eps' for every eps' in {iv_}" for s in range(4)]
        for s in ("s1", "s3"):
            rr = r["radius"][s]
            rh = Fraction(rr["rhohat"])
            rm = Fraction(rr["r_max"])
            rr["rhohat_float"] = float_down(rh)
            rr["r_max_float"] = float_down(rm)
            rr["statement"] = f"r_{s[1]}(eps') >= {fmt(rh, 'down')} eps' for every eps' in {iv_}"
        K4 = 4 * Fraction(U[3])
        c = r["composition"]
        c["K_family_coefficient_exact_upper"] = str(K4)
        c["K_family"] = f"K(eps') <= {fmt(K4, 'up')} / eps' + {KL_UP} for every eps' in {iv_}"
        c["ball"] = f"H^3 ball of radius {fmt(Fraction(r['radius']['s3']['rhohat']), 'down')} eps'"
        c["end_to_end"] = (f"C_tail K(eps') <= {c['C_tail_TC']} ({fmt(K4, 'up')}/eps' + {KL_UP}) for every eps' in {iv_} "
                           "(sum of the five field norms; TC)")
        rt = r["referee_tail_control"]
        rt["tail_radius_family"] = (f"tail radius >= delta_3 (1 - ({fmt(rt['referee_Z_over_eps_upper'], 'up')} eps'/delta_3)^2)"
                                    f"^(1/2)/a for eps' in {iv_}")
        for k, e in r["ends"].items():
            if "nonlinear_radius_lower" in e:
                e["nonlinear_radius_lower"] = float_down(Fraction(r["radius"]["s3"]["r_max"]))
                e["ratio_tail_to_nonlinear"] = float(Fraction(e["tail_radius_lower"]) /
                                                     Fraction(r["radius"]["s3"]["r_max"]))
    r1, r3 = d["rows"]
    d["radius_family"] = ("CERTIFIED (assuming smoothness of the H^s flow): " + r1["radius"]["s1"]["statement"] + "; " +
                          r1["radius"]["s3"]["statement"] + "; " + r3["radius"]["s1"]["statement"] + "; " +
                          r3["radius"]["s3"]["statement"])
    d.setdefault("rounding_log", []).append(LOG)
    json.dump(d, open(p, "w"), indent=1)
    return d


def fix_composition(fam):
    p = os.path.join(OUT, "composition.json")
    d = json.load(open(p))
    for r in d["rows"]:
        e = r["evaluation_amplitude"]
        fr = [x for x in fam["rows"] if x["eps_interval"] == f"(0, {e}]"][0]
        fw = r["family_wide"]
        fw["C3"] = fr["C_family_statement"][3]
        fw["K"] = fr["composition"]["K_family"]
        fw["ball"] = fr["composition"]["ball"]
        fw["radius_H3"] = fr["radius"]["s3"]["statement"]
        fw["radius_H1"] = fr["radius"]["s1"]["statement"]
        tag = "1e-4" if e == "1/10000" else "3e-4"
        rad = json.load(open(os.path.join(OUT, f"radius_e{tag}.json")))
        r3 = Fraction(r["nonlinear_radius_H3_exact"])
        r1 = Fraction(rad["nonlinear_s1"]["r_exact"])
        r["nonlinear_radius_H3_lower"] = float_down(r3)
        r["nonlinear_radius_H1_lower"] = float_down(r1)
        r["nonlinear_radius_H1_exact"] = str(r1)
        r["ball_radius_H3"] = float_down(min(r3, Fraction(r["tail_radius_H3_lower"])))
    d.setdefault("rounding_log", []).append(LOG)
    json.dump(d, open(p, "w"), indent=1)


def fix_radius():
    for tag in ("1e-4", "3e-4"):
        p = os.path.join(OUT, f"radius_e{tag}.json")
        d = json.load(open(p))
        for s in (1, 3):
            n = d[f"nonlinear_s{s}"]
            n[f"radius_H{s}_lower"] = float_down(Fraction(n["r_exact"]))
        d.setdefault("rounding_log", []).append(LOG)
        json.dump(d, open(p, "w"), indent=1)


if __name__ == "__main__":
    fam = fix_family()
    fix_composition(fam)
    fix_radius()
    for r in fam["rows"]:
        print(r["eps_interval"], r["C_family_statement"][3], "|", r["composition"]["K_family"], "|",
              r["radius"]["s1"]["statement"], "|", r["radius"]["s3"]["statement"], "|",
              r["referee_tail_control"]["tail_radius_family"])
