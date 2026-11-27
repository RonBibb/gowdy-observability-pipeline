"""High-precision circular-loop mode transfers in the polar (rotating) frame.

Own derivation (see NOTES.md): for the circular loop U = exp_{U0}(R(t)[cos(k0 th)e_P + sin(k0 th)e_Q]),
with radial/angular frame (e_R, e_Phi), connection omega = k0 cosh R dtheta (times J) and zero temporal
connection, the Jacobi operator on V = (z_R e_R + z_Phi e_Phi) e^{ik theta} reads
  z'' + z'/t + (k^2 + w^2) z - 2 i k w J z + K z = 0,   w = k0 cosh R,  K = diag(k0^2 sinh^2 R, -R'^2),
where -D_theta^2 = -(ik + wJ)^2 and K comes from Rm(V,U_t)U_t - Rm(V,U_th)U_th in curvature -1.
Integration: Gragg-Bulirsch-Stoer (modified midpoint + Neville extrapolation in h^2) in mpmath,
fixed macro steps and fixed depth, so refinement is explicit.  Background R and the accumulated
connection W(t) = int_a^t k0 cosh R are integrated in the same state.
"""
import mpmath as mp


def rhs_factory(k, k0, backward=False):
    k = mp.mpf(k)
    k0 = mp.mpf(k0)
    sign = -1 if backward else 1

    def f(t, s):
        # s = [R, Rt, W, z (ncol x 2), zt (ncol x 2)] flattened: s[3:] grouped in fours per column
        R, Rt = s[0], s[1]
        ch, sh = mp.cosh(R), mp.sinh(R)
        w = k0 * ch
        Rtt = -Rt / t - k0 * k0 * sh * ch
        out = [Rt, Rtt, w]
        kw2 = k * k + w * w
        ikw2 = 2j * k * w
        pR = (k0 * sh) ** 2
        pF = -Rt * Rt
        for c in range(3, len(s), 4):
            zR, zF, vR, vF = s[c], s[c + 1], s[c + 2], s[c + 3]
            # J z = (-zF, zR)
            aR = -vR / t - kw2 * zR + ikw2 * (-zF) - pR * zR
            aF = -vF / t - kw2 * zF + ikw2 * zR - pF * zF
            out += [vR, vF, aR, aF]
        if sign == 1:
            return out
        return out  # backward handled by negative step

    return f


def gbs_step(f, t0, y0, H, depth):
    """One Gragg-Bulirsch-Stoer macro step with sequence n_j = 2j, j=1..depth."""
    table = []
    for j in range(1, depth + 1):
        n = 2 * j
        h = H / n
        z0 = list(y0)
        f0 = f(t0, z0)
        z1 = [a + h * b for a, b in zip(z0, f0)]
        for m in range(1, n):
            fm = f(t0 + m * h, z1)
            z2 = [a + 2 * h * b for a, b in zip(z0, fm)]
            z0, z1 = z1, z2
        fn = f(t0 + H, z1)
        yn = [(a + b + h * c) / 2 for a, b, c in zip(z1, z0, fn)]
        row = [yn]
        for kk in range(1, j):
            ratio = (mp.mpf(n) / (2 * (j - kk))) ** 2 - 1
            prev, prevrow = row[kk - 1], table[j - 2][kk - 1]
            row.append([a + (a - b) / ratio for a, b in zip(prev, prevrow)])
        table.append(row)
    return table[-1][-1], table[-1][-2] if depth > 1 else None


def integrate(f, t0, t1, y0, macro, depth):
    H = (t1 - t0) / macro
    y = list(y0)
    t = t0
    err = mp.mpf(0)
    for _ in range(macro):
        y_new, y_prev = gbs_step(f, t, y, H, depth)
        if y_prev is not None:
            err = max(err, max(abs(a - b) for a, b in zip(y_new, y_prev)))
        y = y_new
        t = t + H
    return y, err


def forward_transfer(a, d, k, k0, R0, Rt0=0, macro=20, depth=12):
    """Terminal z, z_t (2x2, columns = unit initial velocity along e_R, e_Phi) and background at c."""
    a, d, R0, Rt0 = mp.mpf(a), mp.mpf(d), mp.mpf(R0), mp.mpf(Rt0)
    c = a + d
    y0 = [R0, Rt0, mp.mpf(0)]
    for col in range(2):
        e = [mp.mpc(1 if col == 0 else 0), mp.mpc(1 if col == 1 else 0)]
        y0 += [mp.mpc(0), mp.mpc(0), e[0], e[1]]
    y, err = integrate(rhs_factory(k, k0), a, c, y0, macro, depth)
    Z = mp.matrix(2, 2)
    Zt = mp.matrix(2, 2)
    for col in range(2):
        base = 3 + 4 * col
        Z[0, col], Z[1, col], Zt[0, col], Zt[1, col] = y[base], y[base + 1], y[base + 2], y[base + 3]
    return {"c": c, "R": y[0], "Rt": y[1], "W": y[2], "Z": Z, "Zt": Zt, "gbs_last_column_change": err}


def background(a, d, k0, R0, Rt0=0, macro=40, depth=12):
    a, d = mp.mpf(a), mp.mpf(d)
    f = rhs_factory(0, k0)
    y, err = integrate(f, a, a + d, [mp.mpf(R0), mp.mpf(Rt0), mp.mpf(0)], macro, depth)
    return {"R": y[0], "Rt": y[1], "W": y[2], "err": err}


def sv2(M):
    """Singular values (descending) of an n x 2 complex mp matrix via its 2x2 Gram matrix."""
    G = M.H * M
    a, b, c = mp.re(G[0, 0]), G[0, 1], mp.re(G[1, 1])
    tr, det = a + c, a * c - abs(b) ** 2
    disc = mp.sqrt((a - c) ** 2 + 4 * abs(b) ** 2)
    lmax = (tr + disc) / 2
    lmin = det / lmax
    return mp.sqrt(lmax), mp.sqrt(max(lmin, mp.mpf(0)))


def min_right_vector(M):
    G = M.H * M
    E, Vecs = mp.eighe(G)
    i = 0 if E[0] <= E[1] else 1
    return mp.matrix([Vecs[0, i], Vecs[1, i]])


def observation_matrices(res, a, k, k0, initial_row_R0=None):
    """Normalized orbit block and metric-gradient row in the manuscript's normalization.

    orbit: sqrt(c/a) <k> Z ; metric: (sqrt(c/a)/c) * delta lambda_theta(c), with
    delta lambda_theta = -2c(<D_tV,U_th> + <U_t,D_thV>), U_th = k0 sinh R e_Phi, U_t = R_t e_R,
    D_th V = (ik + wJ) z  ->  (D_thV)_R = ik z_R - w z_Phi.
    """
    a = mp.mpf(a)
    c = res["c"]
    k = mp.mpf(k)
    R, Rt = res["R"], res["Rt"]
    s_c = k0 * mp.sinh(R)
    w_c = k0 * mp.cosh(R)
    nw = mp.sqrt(c / a)
    Z, Zt = res["Z"], res["Zt"]
    O = mp.matrix(2, 2)
    r = mp.matrix(1, 2)
    for col in range(2):
        O[0, col] = nw * mp.sqrt(1 + k * k) * Z[0, col]
        O[1, col] = nw * mp.sqrt(1 + k * k) * Z[1, col]
        r[0, col] = -2 * nw * (s_c * Zt[1, col] + Rt * (1j * k * Z[0, col] - w_c * Z[1, col]))
    full = mp.matrix(3, 2)
    for i in range(2):
        for col in range(2):
            full[i, col] = O[i, col]
    for col in range(2):
        full[2, col] = r[0, col]
    out = {"orbit": O, "metric_row": r, "full": full}
    if initial_row_R0 is not None:
        both = mp.matrix(4, 2)
        for i in range(3):
            for col in range(2):
                both[i, col] = full[i, col]
        both[3, 0] = 0
        both[3, 1] = -2 * k0 * mp.sinh(mp.mpf(initial_row_R0))
        out["both_full_metrics"] = both
    return out


def principal_matrices(res, a, k, k0):
    """Leading (transport) prediction of the same normalized matrices, rotating frame.

    orbit  = (<k>/k)[sin(kd)cos W I - i cos(kd) sin W J]
    metric = -2[ s_c (i sin kd sin W, cos kd cos W) + R_t (i sin kd cos W, -cos kd sin W) ]
    with W = int_a^c k0 cosh R dt, s_c = k0 sinh R(c), R_t = R_t(c).
    """
    a = mp.mpf(a)
    c = res["c"]
    d = c - a
    k = mp.mpf(k)
    W = res["W"]
    s_c = k0 * mp.sinh(res["R"])
    Rt = res["Rt"]
    sk, ck = mp.sin(k * d), mp.cos(k * d)
    sw, cw = mp.sin(W), mp.cos(W)
    fac = mp.sqrt(1 + k * k) / k if k != 0 else mp.mpf(1)
    O = mp.matrix(2, 2)
    # I part and J part; J = [[0,-1],[1,0]]
    O[0, 0] = fac * sk * cw
    O[1, 1] = fac * sk * cw
    O[0, 1] = fac * (-1j * ck * sw) * (-1)
    O[1, 0] = fac * (-1j * ck * sw) * (1)
    r = mp.matrix(1, 2)
    r[0, 0] = -2 * (s_c * 1j * sk * sw + Rt * 1j * sk * cw)
    r[0, 1] = -2 * (s_c * ck * cw - Rt * ck * sw)
    full = mp.matrix(3, 2)
    for i in range(2):
        for col in range(2):
            full[i, col] = O[i, col]
    for col in range(2):
        full[2, col] = r[0, col]
    return {"orbit": O, "metric_row": r, "full": full}
