"""Route 4.3: variation of the observation derivative on an admissible H^1 velocity ball around the Ernst node solution.

F(v) = observation of the history with initial velocity U_t(a) + v (V(a) = 0), configurations A and D (also O, B, C).
Norms (s = 1): velocity H^1 = sum (1+k^2)|v_k|^2 on the momentum-constraint subspace; observations with the Exp3 energy
weights raised by one order: orbit rows sqrt(c/a)<k>^2, dlambda(c) rows sqrt(c/a)/(2c) k<k> (i.e. dlambda_theta(c) in H^1),
dLambda(c) row sqrt(c/a)/(2c), dlambda(a) rows k<k>/(2a).

1. b_K = smallest singular value of W DF(0) M^{-1/2} at band K (M = H^1 Gram on unit coordinates).
2. D^2F(0) at band K by central differences of Jacobians (step delta and 2 delta for a Richardson check):
   T[:, p, j] = (DF(delta e_j) - DF(-delta e_j))[:, p] / (2 delta), then weighted. Its bilinear norm is bracketed by an
   alternating power iteration (lower: attained by explicit unit vectors) and the unfolding norm (upper bound for the
   band-K tensor: ||B(x, y)|| <= ||T reshaped (outputs*p) x j||_2).
3. Direct variation ||W(DF(r h) - DF(0))M^{-1/2}|| for the worst direction and random admissible directions, at several
   radii r, against r * ||D^2F(0)||: tests whether the second derivative at the centre controls the whole ball.
Radius (pre-registered): r = b / (2 L_safe), L_safe = 2 x largest observed variation ratio.

usage: python -B local_radius.py K n OUT_JSON [full_tensor 0|1]
"""
import json
import math
import sys
import time

import numpy as np

from config_jacobian import CONFIG_BLOCKS, ConfigJacobian
from ernst_bg import ErnstNode, golden_delay   # v1 closed-form background
from gowdy_core import theta_grid             # v1

BG = ErnstNode()
C_ = BG.a + golden_delay(16)


def weights(cj, config, s=1):
    Kd = cj.K_data
    k = np.concatenate([np.arange(Kd + 1), np.arange(1, Kd + 1)]).astype(float)
    kpos = np.concatenate([np.arange(1, Kd + 1), np.arange(1, Kd + 1)]).astype(float)
    sa = math.sqrt(C_ / BG.a)
    br = lambda x: (1 + x * x) ** 0.5
    w = {"P": sa * br(k) ** (s + 1), "eQ": sa * br(k) ** (s + 1),
         "lam_c_grad": sa / (2 * C_) * kpos * br(kpos) ** s, "lam_c_mean": np.array([sa / (2 * C_)]),
         "lam_a_grad": kpos * br(kpos) ** s / (2 * BG.a)}
    return np.concatenate([w[b] for b in CONFIG_BLOCKS[config]])


def h1_sqrt_inv(cj, s=1):
    """M^{-1/2} for the H^s Gram on unit coordinates, and M^{1/2}."""
    ks = []
    norms = []
    n = cj.n_sim
    th = theta_grid(n)
    for b in cj.basis:
        comp = 0 if np.any(b[0]) else 1
        F = np.fft.rfft(b[comp]) / n
        kk = int(np.argmax(np.abs(F)))
        ks.append(kk)
        norms.append(np.mean(b[comp] ** 2))
    D = np.diag((1 + np.array(ks, float) ** 2) ** s * np.array(norms))
    M = cj.coef_map.T @ D @ cj.coef_map
    w, V = np.linalg.eigh(M)
    return V @ np.diag(w ** -0.5) @ V.T, V @ np.diag(w ** 0.5) @ V.T


_PC = {}


def jac(K, n, v):
    """Jacobian at base velocity v; the transverse channel keeps the background-frame weight e^{P_bg(c)}."""
    Kd = min(K + 64, n // 2 - 1)
    if (K, n) not in _PC:
        _PC[(K, n)] = ConfigJacobian(BG, C_, K, Kd, n, n).P_c
    return ConfigJacobian(BG, C_, K, Kd, n, n, base_velocity=v, row_P_c=_PC[(K, n)])


def main(K, n, out, full_tensor=True):
    t0 = time.time()
    cj0 = jac(K, n, None)
    Mih, Mh = h1_sqrt_inv(cj0)
    nu = cj0.n_unknowns
    rec = {"K": K, "n": n, "K_data": cj0.K_data, "unknowns": nu, "norms": "velocity H^1; observation weights s=1",
           "configs": {}}
    W = {cf: weights(cj0, cf) for cf in CONFIG_BLOCKS}
    A0 = {cf: W[cf][:, None] * cj0.matrix(cf) @ Mih for cf in CONFIG_BLOCKS}
    for cf in CONFIG_BLOCKS:
        sv = np.linalg.svd(A0[cf], compute_uv=False)
        rec["configs"][cf] = {"b_K": float(sv[-1]), "sigma_max": float(sv[0])}
    print(json.dumps({"b_K": {cf: rec["configs"][cf]["b_K"] for cf in CONFIG_BLOCKS}, "t": time.time() - t0}),
          flush=True)

    def vel(x_unit_h1):
        """Velocity field from H^1-unit coordinates x (unit coords u = M^{-1/2} x)."""
        return cj0.expand(Mih @ x_unit_h1)

    def variation(v):
        cj = jac(K, n, v)
        return {cf: W[cf][:, None] * cj.matrix(cf) @ Mih - A0[cf] for cf in CONFIG_BLOCKS}

    # 2. Second-derivative tensor at the centre (in H^1-unit coordinates for both slots).
    if full_tensor:
        T = {}
        for delta in (1e-4, 2e-4):
            cols = {cf: np.zeros((A0[cf].shape[0], nu, nu)) for cf in CONFIG_BLOCKS}
            for j in range(nu):
                e = np.zeros(nu)
                e[j] = 1.0
                vp, vm = variation(vel(delta * e)), variation(vel(-delta * e))
                for cf in CONFIG_BLOCKS:
                    cols[cf][:, :, j] = (vp[cf] - vm[cf]) / (2 * delta)
            T[delta] = cols
            print(json.dumps({"tensor_delta": delta, "t": time.time() - t0}), flush=True)
        rng = np.random.default_rng(3)
        worst = {}
        for cf in CONFIG_BLOCKS:
            Tc = T[1e-4][cf]
            Tc = 0.5 * (Tc + np.transpose(Tc, (0, 2, 1)))     # D^2F is symmetric in its two slots
            asym = float(np.linalg.norm(T[1e-4][cf] - np.transpose(T[1e-4][cf], (0, 2, 1))) /
                         np.linalg.norm(T[1e-4][cf]))
            rich = float(np.linalg.norm(T[1e-4][cf] - T[2e-4][cf]) / np.linalg.norm(T[1e-4][cf]))
            upper = float(np.linalg.norm(Tc.reshape(-1, nu), 2))
            best, bx, by = 0.0, None, None
            for start in range(8):
                y = rng.standard_normal(nu)
                y /= np.linalg.norm(y)
                for _ in range(60):
                    Mx = np.einsum("ipj,j->ip", Tc, y)
                    _, _, Vt = np.linalg.svd(Mx, full_matrices=False)
                    x = Vt[0]
                    My = np.einsum("ipj,p->ij", Tc, x)
                    _, sv, Vt = np.linalg.svd(My, full_matrices=False)
                    y = Vt[0]
                val = float(np.linalg.norm(np.einsum("ipj,p,j->i", Tc, x, y)))
                if val > best:
                    best, bx, by = val, x, y
            worst[cf] = (bx, by)
            rec["configs"][cf].update({"D2F_bilinear_norm_lower": best, "D2F_unfolding_upper": upper,
                                       "slot_asymmetry_rel": asym, "delta_vs_2delta_rel": rich})
        print(json.dumps({cf: [rec["configs"][cf]["D2F_bilinear_norm_lower"],
                               rec["configs"][cf]["D2F_unfolding_upper"]] for cf in CONFIG_BLOCKS}), flush=True)
    else:
        worst = {}

    # 3. Direct variation on spheres of radius r.
    rng = np.random.default_rng(11)
    dirs = {}
    for i in range(6):
        x = rng.standard_normal(nu)
        dirs[f"random{i}"] = x / np.linalg.norm(x)
    for cf in ("A", "D"):
        if cf in worst and worst[cf][0] is not None:
            dirs[f"worst_slot_y_{cf}"] = worst[cf][1]
    _, _, Vt = np.linalg.svd(A0["A"])
    dirs["weakest_input_A"] = Vt[-1]
    top = np.zeros(nu)
    j_hi = int(np.argmax(np.abs(Mih).sum(axis=0)))
    top[j_hi] = 1.0
    dirs["single_coordinate_max_weight"] = top
    radii = (1e-3, 1e-2, 3e-2, 1e-1)
    var = {}
    for name, x in dirs.items():
        var[name] = {}
        for r in radii:
            dv = variation(vel(r * x))
            var[name][str(r)] = {cf: float(np.linalg.norm(dv[cf], 2)) / r for cf in CONFIG_BLOCKS}
        print(json.dumps({"direction": name, "ratios": var[name], "t": time.time() - t0}), flush=True)
    rec["variation_ratio_by_direction_and_radius"] = var
    for cf in CONFIG_BLOCKS:
        obs = max(v[str(r)][cf] for v in var.values() for r in radii)
        L_safe = 2 * max(obs, rec["configs"][cf].get("D2F_bilinear_norm_lower", 0.0))
        b = rec["configs"][cf]["b_K"]
        rec["configs"][cf].update({"largest_observed_variation_ratio": obs, "L_safe": L_safe,
                                   "radius_H1_at_bK": b / (2 * L_safe)})
    rec["wall_s"] = time.time() - t0
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], bool(int(sys.argv[4])) if len(sys.argv) > 4 else True)
