"""Route 6B: outward-rounded enclosures (mpmath.iv) of the first-order block coefficient 2a e^{1/5} sin(pi/(K+2)) and
of the symbol value T(pi/2) = sqrt(b0 - 2 b2 + 2 b4) propagated from the computed band entries.

The block coefficient is the exact bottom of the first-order effective operator on the idealized block (even Q modes
0 < |k| <= K, corrections on all odd modes); the enclosure certifies its value. The T(pi/2) interval only propagates the
stated entry uncertainty through the formula: the entries come from non-validated ODE integration, so it is NOT a
certificate of c2.

usage: python -B r6b_iv.py an_K512_pi2.json OUT.json
"""
import json
import sys
from fractions import Fraction

from mpmath import iv, mp

iv.prec = 120
mp.prec = 120


def main():
    an = json.load(open(sys.argv[1]))
    out = {"block_coefficient": [], "note": __doc__}
    a = iv.mpf(2)
    for K in (8, 16, 32, 64, 128, 256, 512, 1024):
        val = 2 * a * iv.exp(iv.mpf(1) / 5) * iv.sin(iv.pi / (K + 2))
        # outward-rounded 12-digit rational endpoints: still an enclosure of the value
        lo_out = Fraction(int(mp.floor(mp.mpf(val.a) * 10 ** 12)), 10 ** 12)
        hi_out = Fraction(int(mp.ceil(mp.mpf(val.b) * 10 ** 12)), 10 ** 12)
        assert mp.mpf(lo_out.numerator) / lo_out.denominator <= mp.mpf(val.a) and mp.mpf(val.b) <= mp.mpf(hi_out.numerator) / hi_out.denominator
        out["block_coefficient"].append({"K": K, "enclosure_120bit": [mp.nstr(mp.mpf(val.a), 30), mp.nstr(mp.mpf(val.b), 30)],
                                         "enclosure_rational_outward_12digit": [str(lo_out), str(hi_out)]})
    s = an["symbol"][-1]
    err = 1e-6
    b0 = iv.mpf([s["B_kk"] - err, s["B_kk"] + err])
    b2 = iv.mpf([s["B_k+2,k"][0] - err, s["B_k+2,k"][0] + err])
    b4 = iv.mpf([s["B_k+4,k"][0] - err, s["B_k+4,k"][0] + err])
    T = iv.sqrt(b0 - 2 * b2 + 2 * b4)
    out["T_pi2_propagated"] = {"k": s["k"], "entry_halfwidth_assumed": err, "T": [str(mp.mpf(T.a)), str(mp.mpf(T.b))],
                               "label": "numerically observed (entries not validated)"}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(out["block_coefficient"][4]), json.dumps(out["T_pi2_propagated"]))


if __name__ == "__main__":
    main()
