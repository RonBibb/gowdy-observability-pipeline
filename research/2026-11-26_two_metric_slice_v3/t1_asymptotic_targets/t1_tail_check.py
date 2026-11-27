"""Control: tail smallness ratio rho = ||Z(tau0)||_{H^3} / delta on route 1's background (my own implementation).

Z = (V - v*, W, X, Y) = (0, t P_th, 0, t e^P Q_th) at t = 2: W = -2 eps sin th, Y = 2 eps e^{1/5 + eps cos th} cos th,
Y_k = eps e^{1/5} (I_{k-1}(eps) + I_{k+1}(eps)) (e^{eps cos th} = sum I_k(eps) e^{ik th}), normalized coefficients,
||f||_{H^s}^2 = sum (1 + k^2)^s |f_k|^2, squared sum of the components; delta = min(v*, 1 - v*)/(16 A_s),
A_s = 2^s (1 + 2(1 + 1/(2s - 3)))^{1/2}. Exact series in mpmath (60 digits, |k| <= 30, I_{-k} = I_k; the omitted tail is below
(eps/2)^29/29!). Compare route 1 (rho <= 0.92951) and the referee (rho <= 0.92858) at eps = 3e-4.
usage: python -B t1_tail_check.py
"""
import json

import mpmath as mp

mp.mp.dps = 60


def rho(eps, s=3):
    eps = mp.mpf(eps)
    A = mp.mpf(2) ** s * mp.sqrt(1 + 2 * (1 + mp.mpf(1) / (2 * s - 3)))
    delta = mp.mpf("0.5") / (16 * A)
    W2 = 2 * (1 + 1) ** s * eps ** 2
    Y2 = mp.mpf(0)
    for k in range(-30, 31):
        Yk = eps * mp.e ** mp.mpf("0.2") * (mp.besseli(abs(k - 1), eps) + mp.besseli(abs(k + 1), eps))
        Y2 += (1 + k * k) ** s * Yk ** 2
    Z = mp.sqrt(W2 + Y2)
    return {"eps": str(eps), "Z_H3": mp.nstr(Z, 15), "delta": mp.nstr(delta, 15), "rho": mp.nstr(Z / delta, 15),
            "leading_order_rho": mp.nstr(eps * mp.sqrt(16 * (1 + mp.e ** mp.mpf("0.4"))) / delta, 15)}


if __name__ == "__main__":
    out = [rho("3e-4"), rho("1e-4")]
    print(json.dumps({"rows": out, "route1_upper_eps3e-4": 0.92951, "referee_upper_eps3e-4": 0.92858,
                      "route1_Z_H3_upper_eps3e-4": 0.0018961650886934614,
                      "route1_Z_H3_upper_eps1e-4": 0.0006316319574665248}, indent=1))
