"""Route B1: assemble the conditional C_s from the frequency-split lemma (DERIVATION_B1.md sections 3-6).

Inputs (all JSON from this folder):
  constants_v2_e*.json  certified chain pieces (G_s, E_s, F_s, M_s(nu_a), ...), interval upper ends;
  highband_e*.json      certified high-band commutator bound e_Q (K0);
  dn_jets_e*.json       certified sup |d^j dn| (true minus leading unit normal);
  control JSON          certified kappa (true T), N^(j) = sup|d^j nu_c|;
  lemma_*.json          float sigma_D, ell (finite section, leading or true tangent) -- the only uncertified inputs.
Steps (every operation rounds outward through mpmath.iv except the float sigma_D, ell):
  1. khat0_s = lemma(kappa_lead = 0.42200 (H2 lhs), sigma_D, ell, e_Q) for the leading operator (stacked norm);
  2. khat_s (true) >= (khat0_s - a_s) / (1 + b_s), khat_0 = kappa (H2 cell, true operator), with
     a_s = RHS_s + B dn_0 (top order) and b_s the lower-order Leibniz terms (n_c, dn and the nu_a projection) over the
     lower-level true bounds (Lemma P, DERIVATION_B1.md section 6);
  3. gamma chain: g_m = P_m / khat_m,  P_m = Mx_m G_m E_m + sqrt(a/c) F_m,
     C_s <= sqrt(c/a) G_s (g_s + Leib_s + E_s),  Leib_s = (sum_i C(s,i) (sum_{j>=1} C(i,j) N^(j) g_{i-j})^2)^{1/2}.

usage: python -B b1_assemble.py EPS_TAG CONTROL_JSON K0 LEMMA_JSON [LEMMA_JSON ...] > out/assemble_<..>.json
"""
import json
import math
import sys

from mpmath import iv

iv.dps = 40


def U(x):
    return iv.mpf(math.nextafter(float(x), math.inf))


def Lo(x):
    return iv.mpf(math.nextafter(float(x), -math.inf))


def lemma_lower(kap, sD, ell, eQ, n=200001):
    """min over u^2 + v^2 = 1 of kap sqrt(sD^2 v^2 + ((u - ell v)_+)^2) - eQ u; float scan plus a Lipschitz margin:
    the function is Lipschitz in the angle with constant <= kap (sD + 1 + ell) + eQ, so the grid minimum minus
    (pi/2)/(n-1) times that constant is a lower bound."""
    best = math.inf
    for k in range(n):
        th = (math.pi / 2) * k / (n - 1)
        v, u = math.cos(th), math.sin(th)
        val = kap * math.sqrt(sD ** 2 * v ** 2 + max(u - ell * v, 0.0) ** 2) - eQ * u
        best = min(best, val)
    lip = kap * (sD + 1 + ell) + eQ
    return best - (math.pi / 2) / (n - 1) * lip * 1.0001


def beta(phi, kh, s):
    tot = iv.mpf(0)
    for i in range(s + 1):
        inner = sum((math.comb(i, j) * phi[j] / kh[i - j] for j in range(1, i + 1)), iv.mpf(0))
        tot += math.comb(s, i) * inner ** 2
    return iv.sqrt(tot)


def main(tag, ctrl, K0, lemma_files):
    C = json.load(open(f"out/constants_v2_e{tag}.json"))
    HB = json.load(open(f"out/highband_e{tag}.json"))
    DN = json.load(open(f"out/dn_jets_e{tag}.json"))
    J = json.load(open(ctrl))
    kap_true = Lo(J["kappa_lower"])
    kap_lead = Lo(J["h2_cell"]["lhs_lower"])
    N = [iv.mpf(1)] + [U(x) for x in J["terminal"]["N_nu_c_upper"]]
    Na = [iv.mpf(1)] + [U(x) for x in J["initial"]["N_nu_a_upper"]]
    dn = [U(x) for x in DN["sup_dn_upper"]]
    hb = [r for r in HB["rows"] if r["K0"] == K0][0]
    lem = {}
    for f in lemma_files:
        L = json.load(open(f))
        for r in L["levels"]:
            if r["K0"] != K0:
                continue
            key = r["s"]
            cur = lem.get(key)
            sD, ell = r["sigma_D"], r["ell"]
            if cur is None:
                lem[key] = dict(sigma_D=sD, ell=ell, files=[f])
            else:
                cur["sigma_D"] = min(cur["sigma_D"], sD)
                cur["ell"] = max(cur["ell"], ell)
                cur["files"].append(f)
    B = iv.exp(iv.mpf(1) / 2)
    rows = C["rows"]
    c1 = iv.mpf(2) + iv.mpf(7849) / 5000
    c2 = iv.mpf(2) + iv.mpf(7859) / 5000
    sc = iv.sqrt(c2 / 2)
    sa = iv.sqrt(2 / c1)
    kh0 = [kap_lead]
    khT = [kap_true]
    detail = []
    RHSm = [U(rows[m]["G_s_upper"]) - B for m in range(4)]

    def e_low(m):
        # H^m energy of the perturbation (propagator + dn) per unit ||T gamma||_{H^s}, m < s
        return RHSm[m] * (1 / khT[m] + (beta(N, khT, m) if m >= 1 else 0)) + \
            B * (dn[0] / khT[m] + (beta(dn, khT, m) if m >= 1 else 0))

    for s in (1, 2, 3):
        r = rows[s]
        eQ = max(HB["kappa_lower"] - x for x in hb["levels"][s]["kQ_i_lower"])
        sD, ell = lem[s]["sigma_D"], lem[s]["ell"]
        k0 = lemma_lower(float(kap_lead.a), sD, ell, eQ)
        RHS = RHSm[s]
        a_s = RHS + B * dn[0]
        tot = iv.mpf(0)
        for i in range(s + 1):
            inner = sum((math.comb(i, j) * Na[j] * e_low(i - j) for j in range(1, i + 1)), iv.mpf(0))
            tot += math.comb(s, i) * inner ** 2
        b_s = RHS * beta(N, khT, s) + B * beta(dn, khT, s) + iv.sqrt(tot)
        kt = (iv.mpf(k0) - a_s) / (1 + b_s)
        kh0.append(iv.mpf(k0))
        khT.append(iv.mpf(kt.a) if kt.a > 0 else iv.mpf(0))
        detail.append(dict(s=s, K0=K0, e_Q_cert=eQ, sigma_D_float=sD, ell_float=ell, khat_leading_lower=k0,
                           a_s_upper=float(a_s.b), b_s_upper=float(b_s.b), khat_true_lower=float(kt.a),
                           lemma_files=lem[s]["files"]))
    def chain(kh):
        return gamma_chain(rows, kh, N, sc, sa)

    Cs = chain(khT)
    Cs_leading_lemma = chain([kap_true] + kh0[1:])
    # Lemma S applied directly to the TRUE operator (kappa = H2C's certified kappa for the true T; certified e_Q is for
    # the true T), with sigma_D, ell of the true operator taken equal to the float values (the accurate evolved tangent
    # reproduces the leading values to 3-4 digits at pi/2, b1_remainder_bg.py)
    kh_direct = [kap_true]
    for s_ in (1, 2, 3):
        eQ_ = max(HB["kappa_lower"] - x for x in hb["levels"][s_]["kQ_i_lower"])
        kh_direct.append(iv.mpf(lemma_lower(float(kap_true.a), lem[s_]["sigma_D"], lem[s_]["ell"], eQ_)))
    Cs_direct = chain(kh_direct)
    band = [kap_true] + [iv.mpf(x) for x in BAND_KG]
    Cs_band = chain(band)
    out = dict(eps_tag=tag, K0=K0, kappa_true_lower=float(kap_true.a), kappa_leading_lower=float(kap_lead.a),
               khat_leading_lower=[float(x.a) for x in kh0], khat_true_lower=[float(x.a) for x in khT],
               C_s_conditional_upper=Cs, C3_over_C0=Cs[3] / Cs[0] if Cs[3] else None,
               C_s_if_remainder_negligible_upper=Cs_leading_lemma,
               khat_direct_true_lower=[float(x.a) for x in kh_direct], C_s_direct_true_upper=Cs_direct,
               C3_over_C0_direct_true=Cs_direct[3] / Cs_direct[0],
               C_s_at_band_values_upper=Cs_band, band_kg_used=BAND_KG, levels=detail,
               label="C_s_conditional: every input interval-certified except sigma_D and ell (float finite sections "
                     "at the sampled delays, leading tangent); C_s_if_remainder_negligible: in addition khat_true = "
                     "khat_leading (Lemma P not applied); C_s_at_band_values: khat from the finite-band minima (numerically "
                     "observed, upper bounds of the true infimum); C_0 is H2C's certified value",
               H2C_C_upper=J["method_b"]["C_upper"])
    return out


BAND_KG = [0.5307, 0.5320, 0.2686]     # min over the three delays of the true-tangent band values kg_s, K = 256


def gamma_chain(rows, khT, N, sc, sa):
    g, Cs = [], []
    for s in range(4):
        r = rows[s]
        Gs = U(r["G_s_upper"])
        Mx = iv.mpf(max(1.0, r["M_nu_a_upper"]))
        E = [U(x) for x in r["E_s_coef_upper"]]
        F = [U(x) for x in r["F_s_coef_upper"]]
        P = [Mx * Gs * E[t] + sa * F[t] for t in range(3)]
        if khT[s].a <= 0:
            g.append(None)
            Cs.append(None)
            continue
        gs = [P[t] / khT[s] for t in range(3)]
        g.append(gs)
        per = []
        for t in range(3):
            tot = iv.mpf(0)
            for i in range(s + 1):
                inner = sum((math.comb(i, j) * N[j] * g[i - j][t] for j in range(1, i + 1)), iv.mpf(0))
                tot += math.comb(s, i) * inner ** 2
            leib = iv.sqrt(tot)
            per.append(sc * Gs * (gs[t] + leib + E[t]))
        Cs.append(max(float(x.b) for x in per))
    return Cs


if __name__ == "__main__":
    a = sys.argv
    print(json.dumps(main(a[1], a[2], int(a[3]), a[4:]), indent=1))
