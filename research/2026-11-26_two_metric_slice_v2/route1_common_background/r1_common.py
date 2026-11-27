"""Shared interval tools for route 1 (v2 campaign).

Everything here uses mpmath.iv (outward-rounded interval arithmetic) and exact Fractions.

Variables follow low_velocity_tail.tex: V = P_tau = -t P_t, W = t P_th, X = -t e^P Q_t, Y = t e^P Q_th.
In the frame (d_P, e^{-P} d_Q): U_t = -(V, X)/t, U_th = (W, Y)/t, omega_t = -X/t, omega_th = Y/t.
The coefficient M0 of prop:ernst-node-metrics is Mt/t^2 with Mt = sigma J + S,
  sigma = X(1-V) + W Y,
  S11 = 1/4 - 2X^2 + 2Y^2,  S22 = 1/4 - (X^2 - Y^2) - V^2 + W^2,  S12 = V X - W Y.
"""
import math
from fractions import Fraction

import mpmath

iv = mpmath.iv
iv.dps = 40


def ivq(r):
    """Interval enclosing the rational r exactly (outward rounded)."""
    r = Fraction(r)
    return iv.mpf(r.numerator) / r.denominator


def up(x):
    """Float >= upper end of interval x."""
    return math.nextafter(float(x.b), math.inf)


def down(x):
    """Float <= lower end of interval x."""
    return math.nextafter(float(x.a), -math.inf)


def ivstr(x):
    return [mpmath.nstr(x.a, 20), mpmath.nstr(x.b, 20)]


# ------------------------------------------------------------------ Bessel-0 type ODE by Taylor series
class Bessel0Series:
    """Rigorous enclosure of p on [a, a + R) for t p'' + p' + K^2 t p = 0, p(a) = y0, p'(a) = y1.

    p(a + x) = sum_n c_n x^n with exact rational c_n from
        a (n+2)(n+1) c_{n+2} = -(n+1)^2 c_{n+1} - K^2 a c_n - K^2 c_{n-1}   (c_{-1} = 0).
    Tail: with b_n = |c_n| R^n, b_{n+2} <= w1 b_{n+1} + w2 b_n + w3 b_{n-1}, where for n >= N
        w1 + w2 + w3 <= R/a + K^2 R^2 (1 + R/a) / ((N+2)(N+1)) =: Wsum.
    If Wsum <= 1, induction gives b_n <= B = max(b_{N-1}, b_N, b_{N+1}) for every n >= N-1.
    """

    def __init__(self, a, K, y0, y1, L=90, R=None):
        self.a = Fraction(a)
        self.K = int(K)
        a_ = self.a
        K2 = self.K * self.K
        c = [Fraction(y0), Fraction(y1)]
        while len(c) <= L:
            n = len(c) - 2
            prior = c[n - 1] if n >= 1 else Fraction(0)
            rhs = (n + 1) ** 2 * c[n + 1] + K2 * a_ * c[n] + K2 * prior
            c.append(-rhs / (a_ * (n + 2) * (n + 1)))
        self.c = c                     # c_0 .. c_L
        self.L = L
        self.R = Fraction(R) if R is not None else a_ * Fraction(9, 10)
        N = L - 1
        Wsum = self.R / a_ + K2 * self.R ** 2 * (1 + self.R / a_) / ((N + 2) * (N + 1))
        assert Wsum <= 1, "tail recurrence weight exceeds one"
        self.B = max(abs(c[N - 1]) * self.R ** (N - 1), abs(c[N]) * self.R ** N, abs(c[N + 1]) * self.R ** (N + 1))
        self.civ = [ivq(v) for v in c]

    def eval(self, x):
        """Intervals (p, p') at t = a + x for an interval x with 0 <= x, |x| < R."""
        L = self.L
        Riv = ivq(self.R)
        xa = abs(x)
        q = iv.mpf(xa.b) / Riv
        assert q.b < 1
        p = iv.mpf(0)
        for j in range(L, -1, -1):
            p = p * x + self.civ[j]
        dp = iv.mpf(0)
        for j in range(L, 0, -1):
            dp = dp * x + j * self.civ[j]
        B = ivq(self.B)
        pm = iv.mpf([-1, 1])
        p = p + pm * B * q ** (L + 1) / (1 - q)
        dp = dp + pm * (B / Riv) * q ** L * ((L + 1) - L * q) / (1 - q) ** 2
        return p, dp


# ------------------------------------------------------------------ M0 and the reverse inequality
def Mt_norm(V, W, X, Y):
    """Interval upper bound for ||sigma J + S||_2 <= |sigma| + ||S||_2 (S symmetric 2x2)."""
    sigma = X * (1 - V) + W * Y
    S11 = iv.mpf(1) / 4 - 2 * X ** 2 + 2 * Y ** 2
    S22 = iv.mpf(1) / 4 - (X ** 2 - Y ** 2) - V ** 2 + W ** 2
    S12 = V * X - W * Y
    normS = abs(S11 + S22) / 2 + iv.sqrt(((S11 - S22) / 2) ** 2 + S12 ** 2)
    return abs(sigma) + normS


def reverse_inequality(s2d_up, D0_up, D1_up, d):
    """sqrt((1-s)/2) > 2(exp(2d(d D0 + D1)) - 1): returns lhs lower, rhs upper, ratio lower."""
    S = iv.mpf(s2d_up)
    lhs = iv.sqrt((1 - S) / 2)
    rhs = 2 * (iv.exp(2 * d * (d * iv.mpf(D0_up) + iv.mpf(D1_up))) - 1)
    ratio = lhs / rhs
    return {"lhs_lower": down(lhs), "rhs_upper": up(rhs), "ratio_lower": down(ratio),
            "kappa_lower": down(lhs - rhs), "holds": bool(lhs.a > rhs.b)}


# ------------------------------------------------------------------ adaptive bisection over the circle
def bisect_extreme(fun, want, n0, tol, min_width, max_boxes=2_000_000):
    """Rigorous sup ('max', upper ends) or inf ('min', lower ends) of fun over [0, 2pi).

    fun maps an interval of angles to an interval enclosure. Boxes are kept when their bound is
    within tol of the best point value found so far, or when narrower than min_width.
    """
    two_pi = 2 * iv.pi
    boxes = [iv.mpf([(two_pi * j / n0).a, (two_pi * (j + 1) / n0).b]) for j in range(n0)]
    best = None
    final = []
    evals = 0
    while boxes:
        new = []
        for B in boxes:
            val = fun(B)
            pv = fun(iv.mpf(B.mid))
            evals += 2
            if want == "max":
                best = pv.a if best is None else max(best, pv.a)
                if val.b <= best + tol or (B.b - B.a) < min_width:
                    final.append(val.b)
                else:
                    new += [iv.mpf([B.a, B.mid]), iv.mpf([B.mid, B.b])]
            else:
                best = pv.b if best is None else min(best, pv.b)
                if val.a >= best - tol or (B.b - B.a) < min_width:
                    final.append(val.a)
                else:
                    new += [iv.mpf([B.a, B.mid]), iv.mpf([B.mid, B.b])]
        boxes = new
        if len(final) + len(boxes) > max_boxes:
            raise RuntimeError("box budget exceeded")
    if want == "max":
        bound = math.nextafter(float(max(final)), math.inf)
    else:
        bound = math.nextafter(float(min(final)), -math.inf)
    return {"certified_bound": bound, "best_point_value": float(best), "final_boxes": len(final),
            "evaluations": evals}


# ------------------------------------------------------------------ tail-theorem constants
def A_s(s):
    """A_s = 2^s (1 + 2(1 + 1/(2s-3)))^{1/2} (low_velocity_tail.tex l.24), as an interval."""
    return iv.mpf(2) ** s * iv.sqrt(1 + 2 * (1 + iv.mpf(1) / (2 * s - 3)))


def delta_s(s, vstar):
    vs = ivq(vstar)
    m = vs if vs.b <= (1 - vs).a else (1 - vs)
    return m / (16 * A_s(s))
