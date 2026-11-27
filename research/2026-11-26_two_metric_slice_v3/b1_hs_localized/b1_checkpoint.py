"""Route B1 checkpoint (wave B, 18:30Z): one JSON gathering what is certified and what is conditional."""
import json
out = "out/checkpoint_1830.json"
HB = json.load(open("out/highband_e1e-4.json"))
C2 = json.load(open("out/constants_v2_e1e-4.json"))
DN = json.load(open("out/dn_jets_e1e-4.json"))
DNn = json.load(open("out/dn_numeric_e1e-4_pi2.json"))
AS = json.load(open("out/assemble_e1e-4_K256.json"))
QT = json.load(open("out/qturn_configA_e1e-4.json"))
LR = json.load(open("out/lemma_rtrue_pi2_N640.json"))
QC1 = json.load(open("out/qturn_cert_e1e-4.json"))
QC3 = json.load(open("out/qturn_cert_e3e-4.json"))
rec = dict(
    route="B1", eps="1/10000", lam="3/100", cell=["7849/5000", "7859/5000"],
    certified=dict(
        label="interval-certified (outward-rounded mpmath.iv on certified H2/H2C enclosures; every d in the cell)",
        high_band_lemma=dict(
            statement="for gamma with Fourier support in |k| > K0: ||T gamma||_{H^s} >= kQ ||gamma||_{H^s} for the TRUE "
                      "level-s operator T(gamma) = (q Z(a), <Z_t(a), nu_a>), data (0, gamma n_c) at c",
            file="out/highband_e1e-4.json",
            kQ_gamma_form={str(r["K0"]): [L["kQ_gamma_form_lower"] for L in r["levels"]] for r in HB["rows"]}),
        chain_constants=dict(file="out/constants_v2_e1e-4.json",
                             statement="C_s <= max_t (alpha_t/khat_s + beta_t) given (LB_s) ||gamma n_c||_{H^s} <= ||T gamma||_{H^s}/khat_s",
                             C0=C2["C0_check_upper"],
                             alpha_V=[r["alpha_upper"][0] for r in C2["rows"]], beta_V=[r["beta_upper"][0] for r in C2["rows"]],
                             alpha_quotient_V=[r["alpha_quotient_upper"][0] for r in C2["rows"]]),
        remainder_jets=dict(file="out/dn_jets_e1e-4.json", sup_dn_upper=DN["sup_dn_upper"]),
        lemmas="Lemma S (frequency split) and Lemma P (leading -> true) proved in DERIVATION_B1.md"),
    not_certified=dict(
        label="numerically observed (float64 finite sections, three delays 1.5698, pi/2, 1.5718, leading tangent)",
        sigma_D=[L["sigma_D_float"] for L in AS["levels"]], ell=[L["ell_float"] for L in AS["levels"]],
        true_remainder_jets_pi2=DNn["sup_derivatives"]["dn"],
        sigma_D_ell_accurate_true_tangent_pi2=[(L["sigma_D"], L["ell"]) for L in LR["levels"]],
        quarter_turn_configA_band_kg=[QT[-1]["levels"][s]["kg"] for s in range(4)],
        quarter_turn_configA_band_kn=[QT[-1]["levels"][s]["kn"] for s in range(4)]),
    conditional=dict(
        khat_leading_lower=AS["khat_leading_lower"], khat_true_lower=AS["khat_true_lower"],
        C_s_conditional_on_sigmaD_ell_only=AS["C_s_conditional_upper"],
        khat_direct_true_lower=AS["khat_direct_true_lower"], C_s_direct_true=AS["C_s_direct_true_upper"],
        C3_over_C0_direct_true=AS["C3_over_C0_direct_true"],
        direct_true_condition="Lemma S applied to the true operator; conditional on sigma_D, ell of the TRUE level-s "
                              "operator on |k| <= 256 (finite-dimensional; the accurate evolved tangent reproduces the "
                              "leading values to 3-4 digits)",
        C_s_if_remainder_negligible=AS["C_s_if_remainder_negligible_upper"],
        C_s_at_band_values=AS["C_s_at_band_values_upper"], H2C_C=AS["H2C_C_upper"],
        one_level_posted=dict(s=1, C1_upper=AS["C_s_conditional_upper"][1], C1_upper_direct_true=AS["C_s_direct_true_upper"][1],
                              H2C_C1=AS["H2C_C_upper"][1],
                              condition="sigma_D(s=1) >= 0.4815 and ell(s=1) <= 0.0047 on |k| <= 256 for every d in the cell "
                                        "(finite-dimensional; observed at three delays)",
                              label="conditional (not certified)")),
    certified_secondary_quarter_turn=dict(
        file=["out/qturn_cert_e1e-4.json", "out/qturn_cert_e3e-4.json"], script="b1_qturn_cert.py",
        setting="route 1's background, lam = 0, d = pi/4, configuration A, homogeneous reference",
        khat_true_lower={"1e-4": [L["khat_true_lower"] for L in QC1["levels"]], "3e-4": [L["khat_true_lower"] for L in QC3["levels"]]},
        C_s_upper={"1e-4": QC1["C_s_upper"], "3e-4": QC3["C_s_upper"]},
        route1_C={"1e-4": QC1["route1_C"], "3e-4": QC3["route1_C"]},
        C3_over_C0={"1e-4": QC1["C3_over_C0"], "3e-4": QC3["C3_over_C0"]},
        radii={"1e-4": QC1["radii"], "3e-4": QC3["radii"]},
        one_level_for_referee=dict(s=1, eps="1/10000", C1_upper=QC1["C_s_upper"][1], route1_C1=QC1["route1_C"][1]),
        label="interval-certified"),
    verdict="Half turn: no certified improvement of C_s (certified C3/C0 remains H2C's 1.31e5); conditional C3/C0 = 1.19e4. "
            "Quarter turn (secondary): certified C3/C0 = 50.3 (route 1: 736.8), r_3 raised 27.9 times at eps = 1e-4.")
json.dump(rec, open(out, "w"), indent=1)
print(json.dumps(rec["conditional"], indent=1))
