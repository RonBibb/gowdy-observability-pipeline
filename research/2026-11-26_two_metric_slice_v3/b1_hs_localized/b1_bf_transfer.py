"""Route B1F (wave D): QB's transfer bound (b1_qb_transfer.py, same formulas) evaluated with different tangent-remainder
jets, to split the block change into the part that the jets control and the part they cannot.

Per low-band mode l (|l| <= 256), beta_l = ||dE e_l||/(kappa <l>^s) + (3 delta_T/kappa^2) ||E0 e_l||/<l>^s,
delta_T = RHS_0 + B sup|dn| (see b1_qb_transfer.py for dE, E0). beta_l is nondecreasing in every jet sup|d^j dn|, so the
run with dn = 0 is a lower bound of the transfer bound for ANY jets (the jet-independent part: the propagator correction
RHS_0, RHS_3, K^(j) and 3 RHS_0/kappa^2 ||E0 e_l||). Modes:
  qb       : QB's certified jets and N^(j) (control: reproduces out/qb_transfer_pi2_e1e-4.json);
  sharp    : the certified jets and N^(j) of b1_bf_jets.py (explicit second-order background);
  observed : the observed true jets 0.0013, 0.0055, 0.049, 0.93 (numerically observed, wave B), N^(j) of 'sharp';
  zero     : dn = 0 (the jet-independent floor of the bound), N^(j) of 'sharp'.
The transfer certifies sigma_D >= tau only if the Frobenius sum is below sigma_D(leading) - tau; tau = 0.20 (QB's target)
and tau = 0 (the weakest target, any positive sigma_D) are reported. Also the factor F_E = Frobenius of
(3/kappa^2)||E0 e_l||/<l>^s per unit delta_T: whatever the explicit operator, the transfer needs delta_T < sigma_D/F_E.
usage: python -B b1_bf_transfer.py CONTROL_JSON QB_TRANSFER_JSON BF_JETS_JSON MODE > out/bf_transfer_<MODE>.json
"""
import json
import math
import os
import sys
import time
from fractions import Fraction

H2C = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/h2c_composition"
sys.path.insert(0, H2C)
sys.path.insert(0, os.path.join(H2C, "inputs"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mpmath  # noqa: E402

import h2c_lib as LB  # noqa: E402
from h2c_lib import ZERO, iv, up, down  # noqa: E402
from h2_homog import Mode  # noqa: E402
import b1_constants as BC  # noqa: E402

LAM = Fraction(3, 100)
EPS = Fraction(1, 10000)
SIG_LEAD = {1: 0.4824871444123749, 2: 0.5562990135420207, 3: 0.20790596407006126}   # float, as in QB
OBSERVED_DN = [0.0013, 0.0055, 0.049, 0.93]


def U(x):
    return iv.mpf(math.nextafter(float(x), math.inf))


def main(ctrl, qb_json, jets_json, mode):
    t0 = time.time()
    J = json.load(open(ctrl))
    QB = json.load(open(qb_json))
    JT = json.load(open(jets_json))
    kap = iv.mpf(math.nextafter(J["kappa_lower"], -math.inf))
    G = U(J["G0_upper"])
    D = iv.pi / 2
    bg = LB.Bg(EPS, LAM, D, D, smax=3, mode_cls=Mode)
    if mode == "qb":
        dn = [U(x) for x in QB["sup_dn_point_upper"]]
        Nv = [U(x) for x in QB["N_nu_c_point_upper"]]
    else:
        Nv = [U(x) for x in JT["N_nu_c_upper"]]
        if mode == "sharp":
            dn = [U(x) for x in JT["sup_dn_upper"]]
        elif mode == "observed":
            dn = [iv.mpf(x) for x in OBSERVED_DN]
        elif mode == "zero":
            dn = [ZERO] * 4
        else:
            raise SystemExit("mode")
    N = [iv.mpf(1)] + Nv
    Na = [iv.mpf(1)] + [U(x) for x in J["initial"]["N_nu_a_upper"]]
    Kj = [ZERO] + [U(x) for x in J["K"][1:]]
    Bh = iv.exp(iv.mpf(1) / 2)
    RHS0 = G - Bh
    K3, _, _ = BC.wiener_K(bg, 3)
    RHS3 = Bh * (iv.exp(Bh * D * K3) - 1)
    d2 = D
    deltaT = RHS0 + Bh * dn[0]
    levels = []
    for s in (1, 2, 3):
        tot2, totP2, totE2 = ZERO, ZERO, ZERO
        betas, betasP = {}, {}
        for l in range(0, 257):
            L_ = iv.mpf(l)

            def nu_p(p):
                return sum((math.comb(p, r) * L_ ** (p - r) * N[r] for r in range(p + 1)), ZERO)

            def dnu_p(p):
                return sum((math.comb(p, r) * L_ ** (p - r) * dn[r] for r in range(p + 1)), ZERO)

            dE2, dP2, E02 = ZERO, ZERO, ZERO
            for i in range(s + 1):
                tang = Bh * sum((math.comb(i, m) * L_ ** (i - m) * dn[m] for m in range(1, i + 1)), ZERO) + \
                    Bh * sum((math.comb(i, j) * Na[j] * dnu_p(i - j) for j in range(1, i + 1)), ZERO)
                prop = RHS0 * sum((math.comb(i, j) * L_ ** (i - j) * N[j] for j in range(1, i + 1)), ZERO) + \
                    G * G * d2 * sum((math.comb(i, j) * Kj[j] * nu_p(i - j) for j in range(1, i + 1)), ZERO) + \
                    RHS3 * sum((math.comb(i, j) * Na[j] * nu_p(i - j) for j in range(1, i + 1)), ZERO)
                e0 = Bh * sum((math.comb(i, j) * L_ ** (i - j) * N[j] for j in range(1, i + 1)), ZERO) + \
                    Bh * sum((math.comb(i, j) * Na[j] * nu_p(i - j) for j in range(1, i + 1)), ZERO)
                dE2 += math.comb(s, i) * (tang + prop) ** 2
                dP2 += math.comb(s, i) * prop ** 2
                E02 += math.comb(s, i) * e0 ** 2
            w = (1 + L_ ** 2) ** (iv.mpf(s) / 2)
            beta = iv.sqrt(dE2) / (kap * w) + 3 * deltaT / kap ** 2 * iv.sqrt(E02) / w
            betaP = iv.sqrt(dP2) / (kap * w) + 3 * RHS0 / kap ** 2 * iv.sqrt(E02) / w     # jet-independent part
            b, bP = float(up(beta)), float(up(betaP))
            mult = 1 if l == 0 else 2
            tot2 += iv.mpf(b) ** 2 * mult
            totP2 += iv.mpf(bP) ** 2 * mult
            totE2 += (3 / kap ** 2 * iv.sqrt(E02) / w) ** 2 * mult          # per unit delta_T
            if l in (0, 1, 2, 3, 5, 8, 10, 16, 20, 32, 64, 128, 256):
                betas[str(l)] = b
                betasP[str(l)] = bP
        frob, frobP = float(up(iv.sqrt(tot2))), float(up(iv.sqrt(totP2)))
        frobE = float(down(iv.sqrt(totE2)))
        m20, m0 = SIG_LEAD[s] - 0.20, SIG_LEAD[s]
        levels.append(dict(s=s, sigma_D_leading_float=SIG_LEAD[s], margin_target_0p20=m20, margin_target_0=m0,
                           frobenius_bound_upper=frob, frobenius_jet_independent_upper=frobP,
                           gap_ratio_target_0p20=frob / m20, gap_ratio_target_0=frob / m0,
                           jet_independent_gap_ratio_target_0=frobP / m0,
                           pseudo_inverse_factor_per_unit_deltaT_lower=frobE,
                           deltaT_needed_for_any_positive_sigma_upper=m0 / frobE,
                           certifies_target_0p20=bool(frob < m20), certifies_any_positive_sigma=bool(frob < m0),
                           beta_l_upper=betas, beta_l_jet_independent_upper=betasP))
    return dict(point=dict(lam="3/100", eps="1/10000", d="pi/2", configuration="D"), mode=mode,
                sup_dn_used=[float(up(x)) for x in dn], N_nu_c_used=[float(up(x)) for x in Nv],
                kappa_true_lower=float(down(kap)), RHS0_upper=float(up(RHS0)), RHS3_upper=float(up(RHS3)),
                delta_T_upper=float(up(deltaT)), levels=levels, wall_seconds=time.time() - t0,
                label=("interval-certified bounds; sigma_D(leading) float input" if mode in ("qb", "sharp", "zero")
                       else "bound evaluated at numerically observed jets (a floor for any certified jets)"))


if __name__ == "__main__":
    a = sys.argv
    print(json.dumps(main(a[1], a[2], a[3], a[4]), indent=1))
