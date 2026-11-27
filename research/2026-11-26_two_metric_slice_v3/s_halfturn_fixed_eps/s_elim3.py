"""Route S, wave D: the full-map order-3 floor from an augmented order-3 (RI) certificate (s_ri3.py), by the
band-split elimination (DERIVATION 13), and the plain chain for comparison. Interval arithmetic, outward rounding.

Absolute units. X = ||x_e||, L = ||Pi' x_e|| (even |k| <= K_r), xi = ||P y||. The certificate gives
||e|| >= s_E X + lam_a L, s_E = s (1 - (lam_a/mu)^2)^{1/2} (Cauchy-Schwarz), e = Eff'^(3) x_e. With
  ||x_o|| <= O = kap_o X + lam_o xi,  kap_o = eps nu / den, lam_o = 1 / (gamma den), den = 1 - eps^2 rho2 / gamma,
  ||x_oL|| <= O_L = eps nu L + xi / gamma + g O,  g = eps^2 rho2 / gamma,
  ||delta|| <= c1 O + c2 O_L + beta xi,  c1 = eps^2 (alpha2 + (1 + beta) rho2_H), c2 = (1 + beta) eps^2 rho2_L,
  beta = eps alpha1 / gamma,
  ||eps^3 R3 x|| <= m_L (L + O_L) + m_H (X + O),  m_L = eps^3 M_L (all inputs), m_H = eps^3 M_H (|k| >= K_r),
and ||R(eps) x|| >= (xi^2 + (||e|| - ||delta||)_+^2)^{1/2} - ||eps^3 R3 x|| >= xi sin(phi) + (||e|| - ||delta||) cos(phi)
- ||eps^3 R3 x||, the coefficient of L is >= 0 when lam_a = (c2 eps nu cos(phi) + m_L (1 + eps nu)) / cos(phi), and
||x|| <= (1 + kap_o) X + lam_o xi, so ||R(eps) x|| >= min(a_X / (1 + kap_o), a_xi / lam_o) ||x||.

usage: python -B s_elim3.py OUT.json RI3.json SA3.json SAH.json [sin_phi]
"""
import json
import sys

V3S = "/media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps"
sys.path.insert(0, V3S)
import s_hiband as HB  # noqa: E402
from mpmath import iv  # noqa: E402

lo, hi, dn, upf = HB.lo, HB.hi, HB.dn, HB.upf


def band_split(eps_s, s_over, mu_over, nu, al1, al2, gam, ML, rho2L, MH, rho2H, sphi):
    e = iv.mpf(eps_s)
    e2 = e ** 2
    s, mu = iv.mpf(s_over) * e2, iv.mpf(mu_over) * e2
    sp = iv.mpf(sphi)
    cp = iv.sqrt(1 - sp ** 2)
    beta = e * al1 / gam
    den = 1 - e2 * rho2L / gam
    kap, lamo, g = e * nu / den, 1 / (gam * den), e2 * rho2L / gam
    c1 = e2 * (al2 + (1 + beta) * rho2H)
    c2 = (1 + beta) * e2 * rho2L
    mL, mH = e ** 3 * ML, e ** 3 * MH
    lam_a = (c2 * e * nu * cp + mL * (1 + e * nu)) / cp
    if not hi(lam_a) < lo(mu):
        return {"lam_a_over_eps2": upf(lam_a / e2), "certified": False, "reason": "lam_a >= mu"}
    sE = s * iv.sqrt(1 - (lam_a / mu) ** 2)
    aX = cp * sE - cp * (c1 * kap + c2 * g * kap) - mL * g * kap - mH * (1 + kap)
    axi = sp - cp * (c1 * lamo + c2 * (1 / gam + g * lamo) + beta) - mL * (1 / gam + g * lamo) - mH * lamo
    fX, fxi = aX / (1 + kap), axi / lamo
    floor = iv.mpf(min(lo(fX), lo(fxi)))
    return {"lam_a_over_eps2": upf(lam_a / e2), "s_E_over_eps2": dn(sE / e2), "loss_X_over_eps2": upf((cp * (c1 * kap + c2 * g * kap) + mL * g * kap + mH * (1 + kap)) / e2),
            "a_xi_branch_over_eps2": dn(fxi / e2), "full_map_order3_floor_over_eps2": dn(floor / e2), "certified": bool(lo(floor) > 0)}


def plain(eps_s, s_over, nu, al1, al2, gam, M, rho2):
    e = iv.mpf(eps_s)
    e2 = e ** 2
    sig = iv.mpf(s_over) * e2
    den = 1 - e2 * rho2 / gam
    kap_o, lam_o, beta = e * nu / den, (1 / gam) / den, e * al1 / gam
    C2 = rho2 + al2 + beta * rho2
    A1 = 1 + beta + e2 * C2 * lam_o
    sp = sig - e2 * C2 * kap_o
    sg = sp / ((1 + kap_o) * A1 + sp * lam_o)
    full = iv.mpf(lo(sg)) - M * e ** 3
    return {"loss_over_eps2": upf(C2 * kap_o), "full_map_order3_floor_over_eps2_plain": dn(full / e2)}


def main(out, ri, sa3, sah, sphi=0.02):
    R = json.load(open(ri))
    eps_s = "3e-4" if abs(R["eps"] - 3e-4) < 1e-12 else "1e-4"
    S3 = [r for r in json.load(open(sa3))["rows"] if r["eps0"] == eps_s][0]
    SH = [r for r in json.load(open(sah))["rows"] if r["eps0"] == eps_s and r["K1"] == R["K_r"]][0]
    E = R["elimination_constants"]
    nu, al1, al2, gam = iv.mpf(E["nu3_upper"]), iv.mpf(E["alpha1_upper"]), iv.mpf(E["alpha2_upper"]), iv.mpf(E["gamma_lower"])
    ML, rho2L = iv.mpf(S3["M_upper"]), iv.mpf(S3["R2_norm_upper"])
    MH, rho2H = iv.mpf(SH["M_upper"]), iv.mpf(SH["R2_norm_upper"])
    rows = []
    for r in R["results"]:
        if not r.get("ub_ldl_certified_pd"):
            rows.append({"s_over_eps2": r["s_over_eps2"], "mu_over_eps2": r["mu_over_eps2"], "linear_certificate": False})
            continue
        row = {"s_over_eps2": r["s_over_eps2"], "mu_over_eps2": r["mu_over_eps2"], "linear_certificate": True}
        row.update(band_split(eps_s, r["s_over_eps2"], r["mu_over_eps2"], nu, al1, al2, gam, ML, rho2L, MH, rho2H, sphi))
        row.update(plain(eps_s, r["s_over_eps2"], nu, al1, al2, gam, ML, rho2L))
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump({"eps": eps_s, "K1": R["K1"], "K_r": R["K_r"], "constants": {"nu3": E["nu3_upper"], "alpha1": E["alpha1_upper"],
               "alpha2": E["alpha2_upper"], "gamma": E["gamma_lower"], "M_L": S3["M_upper"], "rho2_L": S3["R2_norm_upper"],
               "M_H": SH["M_upper"], "rho2_H": SH["R2_norm_upper"]}, "sin_phi": sphi, "rows": rows,
               "label": "interval-evaluated elimination (band split), conditional on S's sharpened S-a constants until RR reports"},
              open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], *(float(x) for x in sys.argv[5:]))
