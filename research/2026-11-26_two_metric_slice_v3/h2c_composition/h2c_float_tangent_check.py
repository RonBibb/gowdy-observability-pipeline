"""Route H2C: float check of the tangent-derivative bounds (numerically observed; falsifier of the interval jets).

Leading tangents only, analytic derivatives, 400001 points: V0 at c (H2 section 3) for d at the cell ends and pi/2,
nu0 at a for eps in {0, eps_max}. Reports sup |d^j nu|, sup |d^j (1/|V|)| and where sup |d nu| is attained. A certified
jet bound below one of these values would be a bug. p1(c), p2(c) at each d come from a float Bessel ODE integration.

usage: python -B h2c_float_tangent_check.py LAM [EPS_MAX] > out/float_tangent_check_lam<LAM>.json
"""
import json
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp


def p_k(k, c):
    sol = solve_ivp(lambda t, y: [y[1], -y[1] / t - k * k * y[0]], (2.0, c), [1.0, 0.0], rtol=1e-12, atol=1e-14)
    return sol.y[0, -1]


def analyze(V1, V2, x):
    (a0, a1, a2, a3), (b0, b1, b2, b3) = V1, V2
    g = a0 ** 2 + b0 ** 2
    gp = 2 * (a0 * a1 + b0 * b1)
    gpp = 2 * (a1 ** 2 + a0 * a2 + b1 ** 2 + b0 * b2)
    gppp = 2 * (3 * a1 * a2 + a0 * a3 + 3 * b1 * b2 + b0 * b3)
    cr = a0 * b1 - b0 * a1
    crp = a0 * b2 - b0 * a2
    crpp = a1 * b2 + a0 * b3 - b1 * a2 - b0 * a3
    p1 = cr / g
    p2 = (crp * g - cr * gp) / g ** 2
    p3 = ((crpp * g - cr * gpp) * g - 2 * (crp * g - cr * gp) * gp) / g ** 3
    nu = [np.abs(p1), np.sqrt(p2 ** 2 + p1 ** 4), np.sqrt((p3 - p1 ** 3) ** 2 + 9 * p1 ** 2 * p2 ** 2)]
    mu = [g ** -0.5, -0.5 * g ** -1.5 * gp, 0.75 * g ** -2.5 * gp ** 2 - 0.5 * g ** -1.5 * gpp,
          -15 / 8 * g ** -3.5 * gp ** 3 + 9 / 4 * g ** -2.5 * gp * gpp - 0.5 * g ** -1.5 * gppp]
    return dict(min_abs_V=float(np.sqrt(g.min())), argmin_abs_V=float(x[g.argmin()]),
                sup_dnu=[float(v.max()) for v in nu], argsup_dnu=float(x[nu[0].argmax()]),
                sup_dmu=[float(np.abs(v).max()) for v in mu])


def main(lam, eps_max):
    x = np.linspace(0, 2 * np.pi, 400001)
    s = lambda k, j: k ** j * np.sin(k * x + j * np.pi / 2)
    co = lambda k, j: k ** j * np.cos(k * x + j * np.pi / 2)
    out = dict(lam=lam, terminal=[], initial=[])
    for d in (1.5698, math.pi / 2, 1.5718):
        c = 2 + d
        A1, A2 = p_k(1, c), p_k(2, c)
        PHc = 0.2 - 0.5 * math.log(c / 2)
        Bc, B2 = math.exp(PHc) * math.cos(d), math.exp(PHc) * math.cos(2 * d)
        V1 = [-A1 * s(1, j) - 2 * lam * A2 * s(2, j) for j in range(4)]
        V2 = [Bc * co(1, j) + 2 * lam * B2 * co(2, j) for j in range(4)]
        out["terminal"].append(dict(d=d, p1_c=A1, p2_c=A2, **analyze(V1, V2, x)))
    from math import comb
    for eps in (0.0, eps_max):
        h = [co(1, j) + lam * co(2, j) for j in range(4)]
        g1 = [co(1, j) + 2 * lam * co(2, j) for j in range(4)]
        E = np.exp(eps * h[0])
        u1, u2, u3 = eps * h[1], eps * h[2], eps * h[3]
        Ej = [E, u1 * E, (u2 + u1 ** 2) * E, (u3 + 3 * u1 * u2 + u1 ** 3) * E]
        W2 = [math.exp(0.2) * sum(comb(j, i) * Ej[i] * g1[j - i] for i in range(j + 1)) for j in range(4)]
        W1 = [-(s(1, j) + 2 * lam * s(2, j)) for j in range(4)]
        out["initial"].append(dict(eps=eps, **analyze(W1, W2, x)))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(float(eval(sys.argv[1])), float(eval(sys.argv[2])) if len(sys.argv) > 2 else 1e-4)
