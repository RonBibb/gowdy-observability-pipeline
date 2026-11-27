"""Route H2C: the direct H^s estimate (route 1's structure, method (a)) on the half-turn cell, evaluated at leading order.

Method (a) (route 1 NOTES 02:45:35Z, extended to configuration D in DERIVATION_H2C.md section 5) works with the weights
<k>^m on Z itself: the reference transfer B and the Gronwall factor are level-independent up to B^m multiplier norms of
omega and M0 - M_h, and the only recursion is the commutator in the free value,
    kappa_m ||g||_{H^m} <= c_m ||g||_{H^{m-1}} + M_a G_m Y_m R_m + sqrt(a/c) m(mu_a) R_m / (2a),
    c_m = (kappa_h + B) tau_c(m) + B' tau_a(m),   tau(m) = m (sum_i (sum_j |j| w_{m-1}(j) |nu_{i,j}|)^2)^{1/2},
    Y_m = max(qmax + m(nu_c) m(mu_c) m(U_t)(1 + m(om_th)) + 1/(2c) + m(om_t),  m(nu_c) m(mu_c) / (2c)),
    C_m = sqrt(c/a) G_m (Gamma_m + Y_m).
Every multiplier norm m(.) is bounded by a B^m norm (sum_j w_m(j) |phi_j|). A certified version needs upper bounds of
these B^m norms; any such bound is at least the B^m norm of the true function. This script evaluates the B^m norms of
the LEADING tangents V0/|V0|, 1/|V0|, nu0/|nu0|, 1/|nu0| by FFT (float64, 4096 points, analytic periodic functions, so
the coefficients are accurate to about 1e-13), and takes kappa, G, B, the slab and c-values from the certified
method-(b) run. The result is therefore an estimate of the best that method (a) could certify (numerically observed),
to be compared with the certified method-(b) chain. Usage:
    python -B h2c_direct_estimate.py out/halfturn_e1e-4.json out/direct_estimate_e1e-4.json
"""
import json
import math
import sys

import numpy as np

A = 2.0
LAM = 0.03


def wgt(m, j):
    j = np.abs(j)
    return ((j + np.sqrt(j * j + 4.0)) / 2.0) ** m


def coeffs(f):
    n = f.size
    return np.fft.fft(f) / n, np.fft.fftfreq(n, 1.0 / n)


def Bm(f, m):
    c, k = coeffs(f)
    return float(np.sum(wgt(m, k) * np.abs(c)))


def bcomm(f, m):
    c, k = coeffs(f)
    return float(np.sum(np.abs(k) * wgt(m - 1, k) * np.abs(c)))


def main(inp, outp):
    R = json.load(open(inp))
    eps = float(eval(R["eps_max"].replace("/", "/")))
    n = 4096
    x = 2 * np.pi * np.arange(n) / n
    out = dict(source=inp, eps=eps, levels=[])
    # leading terminal tangent over the cell: worst of the two ends and the midpoint
    A1, A2 = 0.159527, -0.751281          # p1(c), p2(c) on the cell (H2 sub-cell enclosures, midpoint values)
    best = None
    for d in (1.5698, math.pi / 2, 1.5718):
        c = A + d
        PHc = 0.2 - 0.5 * math.log(c / A)
        Bc, B2 = math.exp(PHc) * math.cos(d), math.exp(PHc) * math.cos(2 * d)
        V1 = -A1 * np.sin(x) - 2 * LAM * A2 * np.sin(2 * x)
        V2 = Bc * np.cos(x) + 2 * LAM * B2 * np.cos(2 * x)
        r = np.hypot(V1, V2)
        quant = {}
        for m in range(4):
            quant[m] = dict(nu_c_Bm=math.hypot(Bm(V1 / r, m), Bm(V2 / r, m)), mu_c_Bm=Bm(1 / r, m),
                            tau_c=(m * math.hypot(bcomm(V1 / r, m), bcomm(V2 / r, m)) if m >= 1 else 0.0))
        if best is None or quant[3]["tau_c"] > best[1][3]["tau_c"]:
            best = (d, quant)
    d_w, qc = best
    h = np.cos(x) + LAM * np.cos(2 * x)
    N1 = -(np.sin(x) + 2 * LAM * np.sin(2 * x))
    N2 = math.exp(0.2) * np.exp(eps * h) * (np.cos(x) + 2 * LAM * np.cos(2 * x))
    ra = np.hypot(N1, N2)
    qa = {m: dict(nu_a_Bm=math.hypot(Bm(N1 / ra, m), Bm(N2 / ra, m)), mu_a_Bm=Bm(1 / ra, m),
                  tau_a=(m * math.hypot(bcomm(N1 / ra, m), bcomm(N2 / ra, m)) if m >= 1 else 0.0)) for m in range(4)}
    kap = R["kappa_lower"]
    G = R["G0_upper"]
    B = R["B_upper"]
    lhs = R["h2_cell"]["lhs_lower"]
    Bp = 1.0 + 0.0514                                 # sup_k |C_h,k| <= 1 + Delta_C (H2 cell)
    c1, c2 = A + 1.5698, A + 1.5718
    U0, Omt0, Omth0 = R["U"][0], R["Om_t"][0], R["Om_th"][0]
    Gam = None
    Cs = []
    for m in range(4):
        mnu = qc[m]["nu_c_Bm"] if m >= 1 else 1.0
        mmu = qc[m]["mu_c_Bm"] / eps if m >= 1 else 1.0 / (eps * R["h2_cell"]["min_U_over_eps_lower"])
        mmua = qa[m]["mu_a_Bm"] / eps if m >= 1 else 1.0 / (eps * R["h2_cell"]["min_Ua_over_eps_lower"])
        Ma = min(1.0 + qa[m]["tau_a"], qa[m]["nu_a_Bm"]) if m >= 1 else 1.0
        Yx = 1.0 + mnu * mmu * U0 * (1 + Omth0) + 1 / (2 * c1) + Omt0
        Yy = mnu * mmu / (2 * c1)
        Y = np.array([Yx, Yy, 0.0])
        ea = np.array([0.0, 0.0, math.sqrt(A / c1) * mmua / (2 * A)])
        cm = (lhs + B) * qc[m]["tau_c"] + Bp * qa[m]["tau_a"]
        if m == 0:
            Gam = (G * Y + ea) / kap
        else:
            Gam = (cm * Gam + Ma * G * Y + ea) / kap
        C = math.sqrt(c2 / A) * G * (Gam + Y)
        Cs.append(float(C.max()))
        out["levels"].append(dict(m=m, C_m_estimate=float(C.max()), c_m=cm, tau_c=qc[m]["tau_c"], tau_a=qa[m]["tau_a"],
                                  nu_c_Bm=qc[m]["nu_c_Bm"], mu_c_Bm=qc[m]["mu_c_Bm"], nu_a_Bm=qa[m]["nu_a_Bm"],
                                  mu_a_Bm=qa[m]["mu_a_Bm"], M_a=Ma))
    out["delay_used_for_terminal"] = d_w
    out["method_a_C_estimate"] = Cs
    out["method_b_C_certified"] = R["method_b"]["C_upper"]
    out["ratio_a_over_b"] = [Cs[m] / R["method_b"]["C_upper"][m] for m in range(4)]
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("method_a_C_estimate", "method_b_C_certified", "ratio_a_over_b")}))
    for L_ in out["levels"]:
        print(json.dumps(L_))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
