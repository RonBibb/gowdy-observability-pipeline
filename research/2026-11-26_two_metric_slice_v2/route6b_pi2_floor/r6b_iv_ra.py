"""Route 6B: interval enclosure of the closed-form initial-gradient part of the high-mode symbol at th = pi/2.

Leading-order WKB (k -> infinity) for an even-Q kernel mode at d = pi/2: the forced odd-P correction has symbol
v_P = rho_P sin(th) g with rho_P = 2 e^{1/5} I / sqrt(a), I = int_0^{pi/2} sin(2 s) / sqrt(a + s) ds, and its uncancellable
initial-gradient reading contributes (2 a rho_P)^2 = 16 a e^{2/5} I^2 to T(pi/2)^2. Numerically (k = 500) these parts are
1.04097 and 17.337812.

Enclosure of I: composite midpoint rule with N cells in mpmath.iv (outward rounding), plus the rigorous error bound
|I - M_N| <= (pi/2) h^2 M2 / 24, h = pi/(2N), with M2 = 4 w0 + 4 w1 + w2 >= max |f''| on [0, pi/2] for f = sin(2s) w(s),
w = (a + s)^{-1/2}: |w| <= a^{-1/2} = w0, |w'| <= a^{-3/2}/2 = w1, |w''| <= 3 a^{-5/2}/4 = w2.

usage: python -B r6b_iv_ra.py N OUT.json
"""
import json
import sys

from mpmath import iv, mp

iv.prec = 113
mp.prec = 113


def main():
    N = int(sys.argv[1])
    a = iv.mpf(2)
    half_pi = iv.pi / 2
    h = half_pi / N
    S = iv.mpf(0)
    for i in range(N):
        s = (i + iv.mpf(0.5)) * h
        S += iv.sin(2 * s) / iv.sqrt(a + s)
    M = S * h
    w0 = 1 / iv.sqrt(a)
    w1 = 1 / (2 * a * iv.sqrt(a))
    w2 = 3 / (4 * a * a * iv.sqrt(a))
    M2 = 4 * w0 + 4 * w1 + w2
    err = half_pi * h * h * M2 / 24
    E = iv.mpf([-err.b, err.b])
    I = M + E
    rho = 2 * iv.exp(iv.mpf(1) / 5) * I / iv.sqrt(a)
    ra = 16 * a * iv.exp(iv.mpf(2) / 5) * I * I
    f = lambda x: [mp.nstr(mp.mpf(x.a), 20), mp.nstr(mp.mpf(x.b), 20)]
    out = {"N": N, "I": f(I), "rho_P": f(rho), "Ra_part_of_T2": f(ra), "quadrature_error_bound": mp.nstr(mp.mpf(err.b), 5),
           "numerical_k500": {"rho_P": 1.04097, "Ra_part": 17.337812},
           "label": "interval-certified value of the closed-form expression; the expression is the formal k -> infinity "
                    "(WKB) limit, confirmed numerically to 7 digits, not proved with explicit O(1/k) bounds"}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
