"""Rigorous enclosure of the common nodes of modes 6 and 13, then 50-digit field checks and symmetry defects.

Nodes: u_k(t) = (pi/2)[J0(ka)Y0(kt) - Y0(ka)J0(kt)] vanishes at t=a for every k; we need b with u_6(b)=u_13(b)=0.
F(a,b) = (J0(6a)Y0(6b)-Y0(6a)J0(6b), J0(13a)Y0(13b)-Y0(13a)J0(13b)).  A Krawczyk test in mpmath interval
arithmetic, with our own power series for J0, J1, Y0, Y1 and explicit geometric tail bounds (mpmath.iv has no
working Bessel functions), proves a unique zero in a small box.
"""
import json
import math
import platform
import sys
import time

import mpmath as mp

iv = mp.iv
M_TERMS = 70


def _tail(first_bound, ratio):
    assert ratio < 1
    return first_bound / (1 - ratio)


def iv_bessel(x):
    """Return interval enclosures (J0, J1, Y0, Y1) for an interval x with 0 < x <= 8."""
    assert x.a > 0 and x.b <= 8
    s = x * x / 4
    sup_s = s.b
    one = iv.mpf(1)
    # J0
    term, J0 = one, one
    for m in range(1, M_TERMS + 1):
        term = term * (-s) / (m * m)
        J0 = J0 + term
    nxt = (iv.mpf(sup_s) ** (M_TERMS + 1)) / (iv.mpf(math.factorial(M_TERMS + 1)) ** 2)
    r = iv.mpf(sup_s) / ((M_TERMS + 2) ** 2)
    J0 = J0 + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    # J1 = (x/2) sum (-s)^m/(m!(m+1)!)
    term, S1 = one, one
    for m in range(1, M_TERMS + 1):
        term = term * (-s) / (m * (m + 1))
        S1 = S1 + term
    nxt = (iv.mpf(sup_s) ** (M_TERMS + 1)) / (iv.mpf(math.factorial(M_TERMS + 1)) * iv.mpf(math.factorial(M_TERMS + 2)))
    r = iv.mpf(sup_s) / ((M_TERMS + 2) * (M_TERMS + 3))
    S1 = S1 + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    J1 = x / 2 * S1
    # Y0 = (2/pi)(log(x/2)+gamma) J0 + (2/pi) sum_{m>=1} (-1)^{m+1} H_m s^m/(m!)^2
    H = iv.mpf(0)
    term = one
    S = iv.mpf(0)
    for m in range(1, M_TERMS + 1):
        H = H + one / m
        term = term * s / (m * m)
        S = S + (1 if m % 2 == 1 else -1) * H * term
    Hn = H + one / (M_TERMS + 1)
    nxt = Hn * (iv.mpf(sup_s) ** (M_TERMS + 1)) / (iv.mpf(math.factorial(M_TERMS + 1)) ** 2)
    r = 2 * iv.mpf(sup_s) / ((M_TERMS + 2) ** 2)
    S = S + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    Y0 = 2 / iv.pi * (iv.log(x / 2) + iv.euler) * J0 + 2 / iv.pi * S
    # Y1 = -2/(pi x) + (2/pi) log(x/2) J1 - (x/(2pi)) sum_{m>=0} (psi(m+1)+psi(m+2)) (-s)^m/(m!(m+1)!)
    Hm = iv.mpf(0)          # H_m
    term = one              # (-s)^m/(m!(m+1)!)
    S = (Hm + (Hm + 1) - 2 * iv.euler) * term
    for m in range(1, M_TERMS + 1):
        Hm = Hm + one / m
        term = term * (-s) / (m * (m + 1))
        S = S + (Hm + (Hm + one / (m + 1)) - 2 * iv.euler) * term
    Hn1 = Hm + one / (M_TERMS + 1) + one / (M_TERMS + 2)
    nxt = (2 * Hn1 + 2 * iv.euler) * (iv.mpf(sup_s) ** (M_TERMS + 1)) / (
        iv.mpf(math.factorial(M_TERMS + 1)) * iv.mpf(math.factorial(M_TERMS + 2)))
    r = 2 * iv.mpf(sup_s) / ((M_TERMS + 2) * (M_TERMS + 3))
    S = S + iv.mpf([-1, 1]) * _tail(nxt, r.b)
    Y1 = -2 / (iv.pi * x) + 2 / iv.pi * iv.log(x / 2) * J1 - x / (2 * iv.pi) * S
    return J0, J1, Y0, Y1


def F_and_J(A, B):
    """Interval F(a,b) and Jacobian for interval inputs A, B."""
    Fv, Jm = [], []
    for k in (6, 13):
        j0a, j1a, y0a, y1a = iv_bessel(k * A)
        j0b, j1b, y0b, y1b = iv_bessel(k * B)
        Fv.append(j0a * y0b - y0a * j0b)
        Jm.append([k * (-j1a * y0b + y1a * j0b), k * (-j0a * y1b + y0a * j1b)])
    return Fv, Jm


def mp_F(a, b):
    return [mp.besselj(0, k * a) * mp.bessely(0, k * b) - mp.bessely(0, k * a) * mp.besselj(0, k * b)
            for k in (6, 13)]


def krawczyk(a0, b0, rel_half_width):
    ra, rb = abs(a0) * rel_half_width, abs(b0) * rel_half_width
    X = [iv.mpf([a0 - ra, a0 + ra]), iv.mpf([b0 - rb, b0 + rb])]
    Fm, _ = F_and_J(iv.mpf(a0), iv.mpf(b0))
    _, JX = F_and_J(X[0], X[1])
    # midpoint Jacobian (floating) and its inverse
    Jmid = mp.matrix([[mp.mpf(JX[i][j].mid) for j in range(2)] for i in range(2)])
    Y = Jmid ** -1
    Yi = [[iv.mpf(Y[i, j]) for j in range(2)] for i in range(2)]
    dx = [X[0] - a0, X[1] - b0]
    K = []
    for i in range(2):
        val = iv.mpf((a0, b0)[i])
        val = val - (Yi[i][0] * Fm[0] + Yi[i][1] * Fm[1])
        for j in range(2):
            Mij = (1 if i == j else 0) - (Yi[i][0] * JX[0][j] + Yi[i][1] * JX[1][j])
            val = val + Mij * dx[j]
        K.append(val)
    inside = all(K[i].a > X[i].a and K[i].b < X[i].b for i in range(2))
    return {"box_a": str(X[0]), "box_b": str(X[1]), "K_a": str(K[0]), "K_b": str(K[1]),
            "K_strictly_inside_box": bool(inside),
            "K_width_over_box_width": [mp.nstr((K[i].b - K[i].a) / (X[i].b - X[i].a), 5) for i in range(2)]}


def series_crosscheck(points):
    worst = mp.mpf(0)
    for x in points:
        j0, j1, y0, y1 = iv_bessel(iv.mpf(x))
        with mp.workdps(100):
            ref = [mp.besselj(0, x), mp.besselj(1, x), mp.bessely(0, x), mp.bessely(1, x)]
        for enc, val in zip((j0, j1, y0, y1), ref):
            if not (enc.a <= val <= enc.b):
                raise AssertionError(f"mpmath reference outside interval at x={x}")
            worst = max(worst, enc.b - enc.a)
    return mp.nstr(worst, 5)


def u(k, a, t):
    return mp.pi / 2 * (mp.besselj(0, k * a) * mp.bessely(0, k * t) - mp.bessely(0, k * a) * mp.besselj(0, k * t))


def du(k, a, t):
    return mp.pi / 2 * k * (-mp.besselj(0, k * a) * mp.bessely(1, k * t) + mp.bessely(0, k * a) * mp.besselj(1, k * t))


def fields(a, t, g, q, P0, A6, A13, phi, ntheta=512):
    """P~, Q~_t, P~_t on a theta grid for both branches; also w, w_theta."""
    sig = mp.sqrt(g * g + q * q)
    C = q * mp.exp(P0)
    U6, U13 = u(6, a, t), u(13, a, t)
    D6, D13 = du(6, a, t), du(13, a, t)
    rows = []
    for j in range(ntheta):
        th = 2 * mp.pi * j / ntheta
        s6, s13 = mp.sin(6 * th), mp.sin(13 * th + phi)
        c6, c13 = mp.cos(6 * th), mp.cos(13 * th + phi)
        w = A6 * U6 * s6 + A13 * U13 * s13
        wt = A6 * D6 * s6 + A13 * D13 * s13
        wth = A6 * U6 * 6 * c6 + A13 * U13 * 13 * c13
        br = []
        for gs in (g, -g):
            uu = mp.cosh(sig * w) + gs / sig * mp.sinh(sig * w)
            Pw = (sig * mp.sinh(sig * w) + gs * mp.cosh(sig * w)) / uu
            br.append({"Pe": -(P0 + mp.log(uu)) - mp.log(t), "Pe_t": -Pw * wt - 1 / t, "Qe_t": C * t * wth})
        rows.append((w, wt, wth, br))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    out = {"platform": platform.platform()}
    mp.mp.dps = 60
    iv.dps = 70
    out["series_crosscheck_max_enclosure_width"] = series_crosscheck(
        [mp.mpf("0.0104"), mp.mpf("0.0226"), mp.mpf("2.7236"), mp.mpf("5.9011"), mp.mpf("1.3"), mp.mpf("7.9")])
    a_paper, b_paper = mp.mpf("0.0017397911257593386"), mp.mpf("0.45393366671562346")
    root = mp.findroot(lambda a, b: mp_F(a, b), (a_paper, b_paper))
    a0, b0 = root[0], root[1]
    out["root_a"] = mp.nstr(a0, 40)
    out["root_b"] = mp.nstr(b0, 40)
    out["paper_a_b"] = [mp.nstr(a_paper, 17), mp.nstr(b_paper, 17)]
    out["root_minus_paper_relative"] = [mp.nstr((a0 - a_paper) / a0, 5), mp.nstr((b0 - b_paper) / b0, 5)]
    out["ratio_b_over_a"] = mp.nstr(b0 / a0, 30)
    out["inner_frequencies_6a_13a"] = [mp.nstr(6 * a0, 30), mp.nstr(13 * a0, 30)]
    out["krawczyk"] = [krawczyk(a0, b0, mp.mpf(10) ** -30), krawczyk(a0, b0, mp.mpf(10) ** -12)]
    # eigenvalue index: interior sign changes of u_6 and u_13 on (a,b)
    mp.mp.dps = 30
    grid = [a0 + (b0 - a0) * (mp.mpf(i) / 4000) for i in range(1, 4000)]
    changes = {}
    for k in (6, 13):
        vals = [u(k, a0, x) for x in grid]
        changes[k] = sum(1 for v1, v2 in zip(vals, vals[1:]) if v1 * v2 < 0)
    out["interior_sign_changes_u6_u13"] = [changes[6], changes[13]]
    # 50-digit field checks at the computed root
    mp.mp.dps = 50
    g, q, P0 = mp.mpf("0.55"), mp.mpf("0.37"), mp.mpf("0.2")
    A6, A13, phi = mp.mpf("0.02"), mp.mpf("0.014"), mp.pi * mp.sqrt(2)
    checks = {}
    for name, t in (("a", a0), ("b", b0), ("interior_sqrt(ab)", mp.sqrt(a0 * b0))):
        rows = fields(a0, t, g, q, P0, A6, A13, phi, ntheta=2048)
        checks[name] = {
            "max_|w|": mp.nstr(max(abs(r[0]) for r in rows), 5),
            "max_|w_theta|": mp.nstr(max(abs(r[2]) for r in rows), 5),
            "max_|P~+ - P~-|": mp.nstr(max(abs(r[3][0]["Pe"] - r[3][1]["Pe"]) for r in rows), 8),
            "max_|Q~_t| (both branches)": mp.nstr(max(abs(r[3][0]["Qe_t"]) for r in rows), 5),
            "max_|P~_t+ - P~_t-|": mp.nstr(max(abs(r[3][0]["Pe_t"] - r[3][1]["Pe_t"]) for r in rows), 15),
        }
    checks["note"] = ("lambda~ = lambda_seed - 2P - log t + C0 with a branch-independent seed lambda, so the "
                      "lambda~ gap equals 2 x the P~ gap; Q~ is branch independent by construction")
    out["field_checks_at_root_50_digits"] = checks
    # symmetry defects of the initial orbit profile F = al6 cos 6th + al13 cos(13th+phi)
    C = q * mp.exp(P0)
    al6, al13 = -C * A6 / 6, -C * A13 / 13
    norm2 = al6**2 + al13**2
    best = []
    for eps in (1, -1):
        for epsp in (1, -1):
            def defect(c):
                if eps == 1:
                    d2 = al6**2 * abs(mp.expj(6 * c) - epsp) ** 2 + al13**2 * abs(mp.expj(13 * c) - epsp) ** 2
                else:
                    d2 = al6**2 * abs(mp.expj(6 * c) - epsp) ** 2 + al13**2 * abs(mp.expj(-(2 * phi + 13 * c)) - epsp) ** 2
                return mp.sqrt(d2 / norm2)
            cs = [2 * mp.pi * i / 20000 for i in range(20000)]
            vals = sorted((defect(c), c) for c in cs)
            if eps == 1 and epsp == 1:
                vals = [x for x in vals if abs(mp.sin(x[1] / 2)) > mp.sin(mp.mpf("0.1"))]  # leave the identity basin (|c|>0.2)
            cands = []
            for v, c in vals[:10]:
                h = 2 * mp.pi / 20000
                for _ in range(6):        # nested local grids: deterministic refinement of a local minimum
                    loc = sorted((defect(c + h * (j - 50) / 50), c + h * (j - 50) / 50) for j in range(101))
                    v, c = loc[0]
                    h = h / 25
                cands.append((v, c))
            cands.sort()
            v, c = cands[0]
            best.append({"eps": eps, "epsp": epsp, "min_relative_L2_defect": mp.nstr(v, 8), "at_c": mp.nstr(c, 10)})
    out["initial_profile_symmetry_defects_excluding_identity"] = best
    # mean-curvature relative difference at a: (H+ - H-)/H ~ a g w_t / (1 + ...)
    rows = fields(a0, a0, g, q, P0, A6, A13, phi, ntheta=2048)
    sig2 = g * g + q * q
    rel = []
    for w, wt, wth, br in rows:
        lam_seed_t = -sig2 * a0 * wt * wt
        H = [(mp.mpf(3) / (2 * a0) - (lam_seed_t - 2 * (-(b["Pe_t"] + 1 / a0)) - 1 / a0) / 2) for b in br]
        rel.append(abs(H[0] - H[1]) / ((H[0] + H[1]) / 2))
    out["mean_curvature_relative_difference_sup_at_a"] = mp.nstr(max(rel), 8)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout, indent=2)
    print()
