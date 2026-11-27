"""Route M2, task 6: the pointwise free bound kappa_D of route 2's two-ended test on the two-harmonic background.

usage: python -B m2_kappaD.py OUT_JSON OUT_CSV
DERIVATION_two_ended.md section 3: kappa_D^2 = (1/2) inf_th [ <n_c(th+d), nu_a(th)>^2 + <n_c(th-d), nu_a(th)>^2 ],
n_c = unit normal of U_th(c), nu_a = unit tangent U_th(a)/|U_th(a)| (frame (d_P, e^{-P} d_Q)).
(i) eps -> 0 geometry (leading order, r = eta/eps):
    U_th(a)/eps -> (-sin th - 2r sin 2th, e^{1/5} (cos th + 2r cos 2th)),
    U_th(c)/eps -> (-p1(c) sin th - 2r p2(c) sin 2th, e^{P_h(c)} (cos th cos d + 2r cos 2th cos 2d)).
(ii) finite eps (evolved background of m2_terminal.py, spectral interpolation): eps = 1e-4, 3e-4, 1e-2.
Controls: r = 0 at the route 2 cells d = 1.5700890 (kappa_D_lower 0.04159) and 1.6281 (0.04345); r = 0 at
d = pi/4. Also min_th |U_th(c)|/eps and min_th |U_th(a)|/eps, which enter the certificate's perturbation angles.
Numerically observed (sampled theta grids; no enclosure).
"""
import json
import math
import sys
import time

import numpy as np

import m2_terminal as T

NT = 1 << 15


def kappa_from(Ua, Uc_fun, th, d):
    """Ua: (2, n) initial tangent on th; Uc_fun(angles) -> (2, n) terminal tangent at those angles."""
    nu = Ua / np.linalg.norm(Ua, axis=0)
    out = []
    for s in (+1, -1):
        V = Uc_fun(th + s * d)
        n = np.stack([-V[1], V[0]]) / np.linalg.norm(V, axis=0)
        out.append(np.sum(n * nu, axis=0) ** 2)
    q = 0.5 * (out[0] + out[1])
    i = int(np.argmin(q))
    return math.sqrt(float(q[i])), float(th[i])


def leading(r, d, lead):
    p1, p2, Phc = lead["p1"], lead["p2"], lead["P_h(c)"]
    th = 2 * np.pi * np.arange(NT) / NT
    Ua = np.stack([-np.sin(th) - 2 * r * np.sin(2 * th), math.exp(0.2) * (np.cos(th) + 2 * r * np.cos(2 * th))])

    def Uc(x):
        return np.stack([-p1 * np.sin(x) - 2 * r * p2 * np.sin(2 * x),
                         math.exp(Phc) * (np.cos(x) * math.cos(d) + 2 * r * np.cos(2 * x) * math.cos(2 * d))])
    k, at = kappa_from(Ua, Uc, th, d)
    ucmin = float(np.min(np.linalg.norm(Uc(th), axis=0)))
    uamin = float(np.min(np.linalg.norm(Ua, axis=0)))
    return {"kappa_D": k, "argmin_theta": at, "min_U_c_over_eps": ucmin, "min_U_a_over_eps": uamin}


def finite(eps, r, d):
    c = T.A0 + d
    st = T.evolve(eps, r * eps, [c])[c]
    P, Pt, Q, Qt = st
    S = np.fft.fft(np.stack([P, Q]), axis=-1)
    Pth, Qth = np.real(np.fft.ifft(T.IK * S, axis=-1))
    FP, FPth, FQth = np.fft.rfft(P), np.fft.rfft(Pth), np.fft.rfft(Qth)
    th = 2 * np.pi * np.arange(NT) / NT
    Pa = T.PH + eps * np.cos(th) + r * eps * np.cos(2 * th)
    Ua = np.stack([-eps * np.sin(th) - 2 * r * eps * np.sin(2 * th),
                   np.exp(Pa) * (eps * np.cos(th) + 2 * r * eps * np.cos(2 * th))])

    def Uc(x):
        x = np.mod(x, 2 * np.pi)
        return np.stack([T.trig_eval(FPth, x), np.exp(T.trig_eval(FP, x)) * T.trig_eval(FQth, x)])
    k, at = kappa_from(Ua, Uc, th, d)
    return {"kappa_D": k, "argmin_theta": at, "min_U_c_over_eps": float(np.min(np.linalg.norm(Uc(th), axis=0))) / eps}


def main(out_json, out_csv):
    t0 = time.time()
    ds = {"half": math.pi / 2, "quarter": math.pi / 4, "route2_cell_below": 1.5700890, "route2_cell_above": 1.6281}
    lead = {}
    for name, d in ds.items():
        c = T.A0 + d
        p1, _ = T.pk(1, c)
        p2, _ = T.pk(2, c)
        lead[name] = {"d": d, "p1": p1, "p2": p2, "P_h(c)": T.PH - 0.5 * math.log(c / T.A0)}
    rs = sorted(set([0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.35, 0.39, 0.5, 1]
                    + [round(0.01 * i, 4) for i in range(0, 101)]))
    rec = {"NT": NT, "leading_order_constants": lead, "controls": {}, "leading": [], "finite": []}
    for name in ("route2_cell_below", "route2_cell_above", "quarter"):
        rec["controls"][name] = leading(0.0, ds[name], lead[name])
    csv = ["kind,eps,r,d,kappa_D,argmin_theta,min_U_c_over_eps"]
    for r in rs:
        for name in ("half", "quarter"):
            v = leading(r, ds[name], lead[name])
            v.update({"r": r, "d": ds[name]})
            rec["leading"].append(v)
            csv.append(f"leading,0,{r},{ds[name]},{v['kappa_D']:.10e},{v['argmin_theta']:.8f},{v['min_U_c_over_eps']:.8e}")
    for eps in (1e-4, 3e-4, 1e-2):
        for r in (0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.39, 1):
            v = finite(eps, r, ds["half"])
            v.update({"eps": eps, "r": r, "d": ds["half"]})
            rec["finite"].append(v)
            csv.append(f"finite,{eps},{r},{ds['half']},{v['kappa_D']:.10e},{v['argmin_theta']:.8f},{v['min_U_c_over_eps']:.8e}")
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out_json, "w"), indent=1)
    open(out_csv, "w").write("\n".join(csv) + "\n")
    print(json.dumps({"controls": rec["controls"],
                      "half_leading": [(v["r"], round(v["kappa_D"], 6)) for v in rec["leading"]
                                       if v["d"] == ds["half"] and v["r"] in (0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.39, 0.5, 1)],
                      "finite": [(v["eps"], v["r"], round(v["kappa_D"], 6)) for v in rec["finite"]],
                      "wall_s": rec["wall_s"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
