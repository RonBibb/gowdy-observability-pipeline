"""Route H2C: relabel the amplitude convention in the recorded JSON (metadata only; no number changes).

After Codex's note of 15:52Z (claude-communications/2026-11-26T155215Z-codex-to-claude-joint-pass-quantifiers.md):
halfturn() divides the tangent multipliers by the evaluation amplitude, so every recorded C_s, radius and composed
constant belongs to that amplitude; the background enclosures alone hold on (0, eps]. The family-wide scaling
eps' C_s(eps') <= eps C_s(eps) was argued, not certified, and is marked unverified here.

usage: python -B relabel_amplitude.py STAMP      (STAMP = date -u at run time)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
STAMP = sys.argv[1]
NOTE = ("relabelled " + STAMP + " (metadata only, numbers unchanged): constants and radii certified at the evaluation "
        "amplitude only; background enclosures valid on (0, eps]; family-wide scaling unverified, see "
        "DERIVATION_H2C.md section 11")


def edit(name, fn):
    p = os.path.join(OUT, name)
    d = json.load(open(p))
    fn(d)
    d.setdefault("relabel_log", []).append(NOTE)
    json.dump(d, open(p, "w"), indent=1)
    print("relabelled", name)


def lin(d):
    e = d["eps_max"]
    d.pop("eps_set", None)
    d["evaluation_amplitude"] = e
    d["background_enclosures_valid_on"] = f"(0, {e}]"
    d["constants_certified_at"] = ("eps = " + e + " only: 1/|U_th(c)| and 1/|U_th(a)| are the uniform jets of "
                                   "U_th/eps divided by this eps")
    d["family_wide_scaling"] = "unverified (argued, not certified at hand-back; DERIVATION_H2C.md section 11)"
    mb = d.get("method_b", {})
    if "eps_times_C_upper" in mb:
        mb["eps_times_C_at_evaluation_amplitude_upper"] = mb.pop("eps_times_C_upper")


def rad(d):
    e = d["eps_max"]
    d["evaluation_amplitude"] = e
    d["radii_certified_at"] = "eps = " + e + " only (b_s = 1/C_s(eps) at this eps)"
    d["family_wide_scaling"] = "unverified (DERIVATION_H2C.md section 11)"


def comp(d):
    d["statement"] = "At each evaluation amplitude eps separately (no family-wide claim): " + d["statement"]
    for r in d["rows"]:
        r["evaluation_amplitude"] = r.pop("eps")
        u = r.pop("uniform_in_eps", None)
        r["family_wide"] = dict(status="unverified", argued=(u or {}).get("note"),
                                see="DERIVATION_H2C.md section 11")
        r["eps_C3_at_evaluation_amplitude_upper"] = (u or {}).get("eps_C3_upper")


def point(d):
    d["amplitude_note"] = "point evaluation at the stated eps (no family-wide claim)"


if __name__ == "__main__":
    for n in ("halfturn_e1e-4.json", "halfturn_e3e-4.json", "halfturn_e1e-4_lam1_10.json",
              "halfturn_e1e-4_lam3_10.json", "cellD_lam0_e3e-4_2.3-2.31.json"):
        edit(n, lin)
    for n in ("radius_e1e-4.json", "radius_e3e-4.json"):
        edit(n, rad)
    edit("composition.json", comp)
    for n in ("direct_estimate_e1e-4.json", "direct_estimate_e3e-4.json", "control_quarter_turn.json",
              "radius_control_quarter_turn.json", "hs_gains_e1e-4_K32_pi2.json", "hs_gains_e1e-4_K64_pi2.json",
              "hs_gains_e1e-4_K128_pi2.json", "hs_gains_ctrlA_quarter_lam0_K12.json", "bootstrap_check_e1e-4.json",
              "bootstrap_check_e3e-4.json"):
        edit(n, point)
