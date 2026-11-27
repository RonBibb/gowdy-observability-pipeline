"""Exact zero of the transported rotation rate at k0 th = 0 (where it is largest), at the v1 parameters.
r(0; d) = q eps u'(c) - k0^2 u(c) F_w(eps u(c)) / (q u'(c)),  F_w = s sinh(s w) + g cosh(s w)   (per unit th, eps factored
as in route 2's code). Leading order: d_c = q^2 eps / (a g k0^2). mpmath at 30 digits; numerically observed.
Usage: python -B dc_exact.py > dc_exact.json
"""
import json

import mpmath as mp

mp.mp.dps = 30
a, k0 = mp.mpf(8) / 5, 4
eps, g, q = mp.mpf("0.12"), mp.mpf("0.55"), mp.mpf("0.37")
s = mp.sqrt(g ** 2 + q ** 2)
A0, B0 = mp.besselj(0, k0 * a), mp.bessely(0, k0 * a)


def u(t):
    return mp.pi / 2 * (A0 * mp.bessely(0, k0 * t) - B0 * mp.besselj(0, k0 * t))


def up(t):
    return mp.pi * k0 / 2 * (-A0 * mp.bessely(1, k0 * t) + B0 * mp.besselj(1, k0 * t))


def rate0(d):
    c = a + d
    w = eps * u(c)
    Fw = s * mp.sinh(s * w) + g * mp.cosh(s * w)
    return q * eps * up(c) - k0 ** 2 * u(c) * Fw / (q * up(c))


lead = q ** 2 * eps / (a * g * k0 ** 2)
root = mp.findroot(rate0, lead)
print(json.dumps(dict(leading_order=mp.nstr(lead, 12), exact_zero=mp.nstr(root, 12),
                      relative_difference=mp.nstr((lead - root) / root, 6),
                      check_rate_at_root=mp.nstr(rate0(root), 3)), indent=1))
