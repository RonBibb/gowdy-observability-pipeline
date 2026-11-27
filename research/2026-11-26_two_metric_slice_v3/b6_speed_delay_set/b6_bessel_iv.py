"""Route B6: rigorous interval enclosures of the eps = 0 longitudinal cross product and speed symbol.

Independent of route 6R's validated Taylor stepper: everything here comes from the convergent power series
  J0(x) = sum_{m>=0} t_m,  t_m = (-1)^m z^m/(m!)^2,  z = x^2/4,
  Y0(x) = (2/pi) [ (ln(x/2) + gamma) J0(x) + S(x) ],  S(x) = -sum_{m>=1} H_m t_m     (DLMF 10.8.2),
evaluated in mpmath interval arithmetic (outward rounding) with a rigorous geometric bound on the series tail.
With a = 2 the EPD mode solution with u(2) = 0, u'(2) = 1 is
  u_k(t) = pi [J0(2k) Y0(kt) - Y0(2k) J0(kt)] = 2 [ J0(2k) J0(kt) ln(t/2) + J0(2k) S(kt) - S(2k) J0(kt) ],
so gamma and ln k cancel exactly. Derivatives use d/dx z^m = (2m/x) z^m term by term.
"""
from fractions import Fraction as Fr
import math

from mpmath import iv, mp, mpf


def set_dps(d):
    iv.dps = d
    mp.dps = d


def ivq(q):
    """Point interval enclosing a rational (Fraction or int)."""
    q = Fr(q)
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def series_JS(x, deriv=False):
    """Enclosures of J0(x), S(x) (and J0'(x), S'(x) if deriv) for an interval x > 0.

    Tail: for m > M with (M+2)^2 >= 4 z_hi the ratio of successive |terms| of every series used here is at most
    rho = z_hi/(M+2)^2 * (1 + 1/(M+2)) * (M+2)/(M+1) <= 0.3 (H_{m+1}/H_m <= 1 + 1/(m+1); the derivative series carry
    an extra factor (m+1)/m), so each tail is at most |next term| / (1 - rho)."""
    z = x * x / 4
    zhi = float(z.b) if hasattr(z, "b") else float(z)
    Mmin = int(math.ceil(2 * math.sqrt(zhi))) + 4
    small = mpf(10) ** (-(iv.dps - 5))
    t = iv.mpf(1)
    H = iv.mpf(0)
    J = iv.mpf(1)
    S = iv.mpf(0)
    Jd = iv.mpf(0)
    Sd = iv.mpf(0)
    m = 0
    while True:
        m += 1
        t = t * (-z) / (m * m)
        H = H + iv.mpf(1) / m
        J = J + t
        S = S - H * t
        if deriv:
            Jd = Jd + (2 * m) * t / x
            Sd = Sd - (2 * m) * H * t / x
        if m >= Mmin and abs(t).b * (2 * m + 2) * (H.b + 1) < small:
            break
    M = m
    # next terms (m = M+1) in absolute value, as upper bounds
    tn = abs(t * z / ((M + 1) ** 2))
    Hn = H + iv.mpf(1) / (M + 1)
    rho = zhi / (M + 2) ** 2 * (1 + 1 / (M + 2)) * (M + 2) / (M + 1)
    assert rho <= 0.3, rho
    fac = 1 / (1 - rho) * 1.0000001
    eJ = (tn * fac).b
    eS = (Hn * tn * fac).b
    J = J + iv.mpf([-eJ, eJ])
    S = S + iv.mpf([-eS, eS])
    out = {"J0": J, "S": S}
    if deriv:
        eJd = (tn * (2 * (M + 1)) / x.a * fac * 2).b if hasattr(x, "a") else (tn * (2 * (M + 1)) / x * fac * 2).b
        eSd = (Hn * tn * (2 * (M + 1)) / x.a * fac * 2).b if hasattr(x, "a") else (Hn * tn * (2 * (M + 1)) / x * fac * 2).b
        out["J0d"] = Jd + iv.mpf([-eJd, eJd])
        out["Sd"] = Sd + iv.mpf([-eSd, eSd])
    return out


def cross(k, c, deriv=False):
    """Enclosures of u_k(c) (and u_k'(c)), J0(2k) for an interval c > 2; k >= 1."""
    A = series_JS(iv.mpf(2 * k), deriv=False)
    B = series_JS(k * c, deriv=deriv)
    L = iv.log(c / 2)
    u = 2 * (A["J0"] * B["J0"] * L + A["J0"] * B["S"] - A["S"] * B["J0"])
    out = {"u": u, "J0_2k": A["J0"], "S_2k": A["S"]}
    if deriv:
        ud = 2 * (A["J0"] * (k * B["J0d"] * L + B["J0"] / c) + A["J0"] * k * B["Sd"] - A["S"] * k * B["J0d"])
        out["ud"] = ud
    return out


def R_symbol(k, c):
    """Enclosure of R(k) = ||dv_k||_{H^2} / ||O_k|| per unit H^3 input at eps = 0 (T1's norms)."""
    if k == 0:
        return 1 / (iv.sqrt(2) * abs(iv.log(c / 2))), None
    X = cross(k, c)
    br = iv.sqrt(1 + iv.mpf(k * k))
    R = 2 * abs(X["J0_2k"]) / (abs(X["u"]) * br * iv.sqrt(1 + 2 * iv.mpf(k * k)))
    return R, X


def dps_for(kc_max):
    """Working precision: the largest series term is about exp(kc)/(2 pi kc)."""
    return int(kc_max / math.log(10)) + 60


def lo(x):
    """Float lower bound (one step below the nearest double, so it stays a lower bound)."""
    return math.nextafter(float(x.a), -math.inf)


def hi(x):
    """Float upper bound."""
    return math.nextafter(float(x.b), math.inf)


def mid(x):
    return float(x.mid)
