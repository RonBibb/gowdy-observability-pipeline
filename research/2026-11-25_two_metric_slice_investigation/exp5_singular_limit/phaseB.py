"""Phase B on the in-region background: two-slice gains and the response of the limiting fields.

Background: the driver family of low_velocity_tail.tex (a = 1, eps = 2.5e-4, P_tau = 0.36), rho = 0.481.
Unknowns: both velocities f = (f_P, f_Q), dP_t(a) = f_P, dQ_t(a) = e^{-P(a)} f_Q, dP(a) = dQ(a) = 0, energy norm L^2.
Observation channels (Experiment 3 normalization, a = 1, c = 1 + d):
  OP, OQ = sqrt(c) (dP, e^P dQ)(c) in H^1;  Ra = dlambda_th(a)/2, Rc = sqrt(c) dlambda_th(c)/(2c) in L^2;
  Lc = sqrt(c)(mean dlambda(c) - mean dlambda(a))/(2c) (common anchor dlambda(a, 0) = 0);
  Hc = sqrt(c)(dlambda(c,.) - dlambda(a,.))/(2c) in L^2.
Sets: O1 = {OP, OQ}; O2 = O1 + {Ra, Rc}; O3 = O2 + {Lc}; O3h = O1 + {Ra, Hc}.
Method: exact linearization about the numerically evolved background, demodulated per input mode (perturbation
e^{ik th} u, u on NS angles, offsets |j| <= NS/3), fixed-step GBS; banded Hermitian Gramians over k in [-K, K]
(responses to e^{-ik th} by conjugation), periodic momentum constraint by exact projection.
Subcommands: validate | observe <label> <d> <K> | gains <label> <Kmax> | limits <label>
"""
import json
import math
import sys
import time

import mpmath as mp
import numpy as np
from scipy.linalg import eig_banded, svd

import lowvel_eval as le

SPEED, EPS, A0 = 0.36, 0.00025, 1.0
NS = 24
SCR = "/mnt/linux-research/research-scratch/2026-11-25_gowdy/exp5_singular_limit"
CHANNELS = ("OP", "OQ", "Ra", "Rc", "Hc")
SETS = {"O1": ("OP", "OQ"), "O2": ("OP", "OQ", "Ra", "Rc"), "O3": ("OP", "OQ", "Ra", "Rc", "Lc"),
        "O3h": ("OP", "OQ", "Ra", "Hc")}
DELAYS = {"d1": 0.02, "d2": math.pi/(160 + (math.sqrt(5) - 1)/2)}


def background_initial(n):
    th = 2*np.pi*np.arange(n)/n
    P, Q = EPS*np.cos(th), EPS*np.sin(th)
    y, _ = le.initial_state(le.Spectral(n), P, SPEED + 0*th, Q, 0*th)
    return y


def node_delay(k=32):
    """First d > 0 with u_k(1 + d) = 0, u_k(t) = (pi/2)[J0(k)Y0(kt) - Y0(k)J0(kt)] (a = 1)."""
    mp.mp.dps = 30
    f = lambda t: mp.besselj(0, k)*mp.bessely(0, k*t) - mp.bessely(0, k)*mp.besselj(0, k*t)
    return float(mp.findroot(f, 1 + mp.pi/k) - 1)


class Demod:
    def __init__(self, kvec, ns=NS, c=SPEED, nseq=(2, 4, 6, 8, 10, 12, 14, 16), h_max=0.5, cfl=1.0, kmax=None):
        self.ns, self.J, self.c, self.nseq, self.h_max, self.cfl = ns, ns//3, c, nseq, h_max, cfl
        j = np.fft.fftfreq(ns, 1.0/ns)
        self.j = j
        self.mask = (np.abs(j) <= self.J).astype(float)
        jd = j.copy()
        jd[ns//2] = 0.0
        self.ikb, self.mk2b = 1j*jd, -(j*j)
        self.k = np.asarray(kvec, dtype=float)
        kj = self.k[:, None] + j[None, :]
        self.ikp, self.mk2p = 1j*kj, -(kj*kj)
        self.kmax = float(np.max(np.abs(self.k))) + 8 if kmax is None else float(kmax)
        self.tau_ref = 0.0
        self.theta = 2*np.pi*np.arange(ns)/ns

    def bd(self, f):
        F = np.fft.fft(f, axis=-1)
        return np.fft.ifft(self.ikb*F, axis=-1).real, np.fft.ifft(self.mk2b*F, axis=-1).real

    def pd(self, u):
        F = np.fft.fft(u, axis=-1)
        return np.fft.ifft(self.ikp*F, axis=-1), np.fft.ifft(self.mk2p*F, axis=-1)

    def pd1(self, u):
        return np.fft.ifft(self.ikp*np.fft.fft(u, axis=-1), axis=-1)

    def projb(self, f):
        return np.fft.ifft(self.mask*np.fft.fft(f, axis=-1), axis=-1).real

    def projp(self, u):
        return np.fft.ifft(self.mask*np.fft.fft(u, axis=-1), axis=-1)

    def rhs(self, tau, B, U):
        c = self.c
        r = tau - self.tau_ref
        P, Pt, Qt = B[0] + c*r, B[1] + c, B[3]
        Pth, Pthth = self.bd(B[0])
        Qth, Qthth = self.bd(B[2])
        e2 = math.exp(-2*tau)
        E = np.exp(2*P)
        A = Qt*Qt - e2*Qth*Qth
        Bq = Qt*Qt + e2*Qth*Qth
        dB = self.projb(np.stack([B[1], e2*Pthth + E*A, Qt, e2*Qthth - 2*Pt*Qt + 2*e2*Pth*Qth,
                                  (2*c + B[1])*B[1] + e2*Pth*Pth + E*Bq]))
        dP, dPt, dQ, dQt = U[:, 0], U[:, 1], U[:, 2], U[:, 3]
        dPth, dPthth = self.pd(dP)
        dQth, dQthth = self.pd(dQ)
        dA = 2*Qt*dQt - 2*e2*Qth*dQth
        dBq = 2*Qt*dQt + 2*e2*Qth*dQth
        dU = self.projp(np.stack([dPt, e2*dPthth + 2*E*dP*A + E*dA, dQt,
                                  e2*dQthth - 2*(dPt*Qt + Pt*dQt) + 2*e2*(dPth*Qth + Pth*dQth),
                                  2*Pt*dPt + 2*e2*Pth*dPth + 2*E*dP*Bq + E*dBq], axis=1))
        return dB, dU

    def gbs(self, tau, B, U, H):
        fB0, fU0 = self.rhs(tau, B, U)
        prev = None
        for jj, nj in enumerate(self.nseq):
            h = H/nj
            zB0, zU0, zB1, zU1 = B, U, B + h*fB0, U + h*fU0
            for m in range(1, nj):
                gB, gU = self.rhs(tau + m*h, zB1, zU1)
                zB0, zU0, zB1, zU1 = zB1, zU1, zB0 + 2*h*gB, zU0 + 2*h*gU
            gB, gU = self.rhs(tau + H, zB1, zU1)
            row = [((zB0 + zB1 + h*gB)/2, (zU0 + zU1 + h*gU)/2)]
            for kk in range(1, jj + 1):
                ratio = (nj/self.nseq[jj - kk])**2
                (pB, pU), (oB, oU) = row[kk - 1], prev[kk - 1]
                row.append((pB + (pB - oB)/(ratio - 1), pU + (pU - oU)/(ratio - 1)))
            prev = row
        B1, U1 = prev[-1]
        return self.projb(B1), self.projp(U1)

    def evolve(self, B0, U0, tau0, targets):
        self.tau_ref = tau0
        B = np.array(B0, dtype=float)
        B[1] = B[1] - self.c
        B, U = self.projb(B), self.projp(np.array(U0, dtype=complex))
        tau, outs = tau0, []
        direction = 1 if targets[-1] >= tau0 else -1
        for target in targets:
            while direction*(target - tau) > 1e-14:
                ref = tau if direction > 0 else target
                H = min(self.h_max, self.cfl/(math.exp(-ref)*self.kmax))
                if direction*(tau + direction*H - target) > 0:
                    H = abs(target - tau)
                B, U = self.gbs(tau, B, U, direction*H)
                tau += direction*H
            outs.append((B.copy(), U.copy(), tau))
        return outs

    def offsets(self, arr):
        """fft-ordered coefficient arrays -> offsets j = -J..J along the last axis."""
        idx = np.arange(-self.J, self.J + 1) % self.ns
        return arr[..., idx]


def initial_perturbations(dm, B0, kvec):
    """Inputs: comp 0 -> f_P = e^{ik th}, comp 1 -> f_Q = e^{ik th}. Returns U0, Ra offsets, defects, anchor C."""
    M = 2*len(kvec)
    U0 = np.zeros((M, 5, dm.ns), dtype=complex)
    U0[0::2, 1, :] = -A0
    U0[1::2, 3, :] = -A0*np.exp(-B0[0])[None, :]
    Pth, _ = dm.bd(B0[0])
    Qth, _ = dm.bd(B0[2])
    E = np.exp(2*B0[0])
    rho = 2*(U0[:, 1]*Pth + E*U0[:, 3]*Qth)
    rho_hat = dm.mask*np.fft.fft(rho, axis=-1)/dm.ns
    kk = np.repeat(np.asarray(kvec, float), 2)[:, None] + dm.j[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ell_hat = np.where(kk != 0, rho_hat/(1j*kk), 0)
    defect = np.where(kk == 0, rho_hat, 0).sum(axis=-1)
    U0[:, 4, :] = np.fft.ifft(ell_hat*dm.ns, axis=-1)
    anchor = -ell_hat.sum(axis=-1)
    return U0, rho_hat, ell_hat, defect, anchor


def observe_chunk(kvec, d, ns=NS, cfl=1.0, nseq=(2, 4, 6, 8, 10, 12, 14, 16)):
    dm = Demod(np.repeat(kvec, 2), ns=ns, cfl=cfl, nseq=nseq)
    Bfull = background_initial(ns)
    U0, rho_hat, ell_hat, defect, anchor = initial_perturbations(dm, Bfull, kvec)
    c_t = A0 + d
    tau_c = -math.log(c_t)
    (Bc, Uc, _), = dm.evolve(Bfull, U0, 0.0, [tau_c])
    Pc = Bc[0] + dm.c*(tau_c - 0.0)
    kk = np.repeat(np.asarray(kvec, float), 2)[:, None] + dm.j[None, :]
    w1 = np.sqrt(1 + kk*kk)
    uP, uQ, uL = Uc[:, 0], Uc[:, 2], Uc[:, 4]
    s = math.sqrt(c_t)
    ch = {"OP": s*w1*np.fft.fft(uP, axis=-1)/ns,
          "OQ": s*w1*np.fft.fft(np.exp(Pc)[None, :]*uQ, axis=-1)/ns,
          "Ra": rho_hat/2,
          "Rc": s/(2*c_t)*1j*kk*np.fft.fft(uL, axis=-1)/ns,
          "Hc": s/(2*c_t)*(np.fft.fft(uL, axis=-1)/ns - ell_hat)}
    ch = {name: dm.mask*arr for name, arr in ch.items()}
    Lc = np.where(kk == 0, ch["Hc"], 0).sum(axis=-1)
    out = {name: dm.offsets(arr) for name, arr in ch.items()}
    out["Lc"] = Lc
    out["defect"] = defect/2
    out["anchor"] = anchor
    out["phys"] = {"dP_c": dm.offsets(np.fft.fft(uP, axis=-1)/ns), "dQ_c": dm.offsets(np.fft.fft(uQ, axis=-1)/ns),
                   "dlam_c": dm.offsets(np.fft.fft(uL, axis=-1)/ns), "dlam_a": dm.offsets(ell_hat)}
    return out


def tensor_full(chunks_by_k, K):
    """A[ch] of shape (2K+1, 2, 2J+1) over k = -K..K from responses for k = 0..K (conjugation for k < 0)."""
    names = CHANNELS
    J = (chunks_by_k["OP"].shape[-1] - 1)//2
    A = {}
    for name in names:
        pos = chunks_by_k[name][:2*(K + 1)].reshape(K + 1, 2, 2*J + 1)
        neg = np.conj(pos[1:][::-1, :, ::-1])
        A[name] = np.concatenate([neg, pos], axis=0)
    for name in ("Lc", "defect", "anchor"):
        pos = chunks_by_k[name][:2*(K + 1)].reshape(K + 1, 2)
        A[name] = np.concatenate([np.conj(pos[1:][::-1]), pos], axis=0)
    return A, J


def banded_gramian(A, J, K, channels):
    """Lower band ab[u, i] = G[i+u, i], G = sum over channels of A^H A, columns col = 2(k+K) + comp."""
    N = 2*(2*K + 1)
    bw = 4*J + 1
    bwc = bw + 2*(2*J + 1) + 2
    ab = np.zeros((bwc + 1, N), dtype=complex)
    for name in channels:
        if name == "Lc":
            continue
        T = A[name]
        for dlt in range(0, 2*J + 1):
            for c in (0, 1):
                for c2 in (0, 1):
                    if dlt == 0 and c2 < c:
                        continue
                    low = T[0:2*K + 1 - dlt, c, dlt:2*J + 1]
                    high = T[dlt:2*K + 1, c2, 0:2*J + 1 - dlt]
                    val = np.sum(np.conj(high)*low, axis=-1)
                    u = 2*dlt + c2 - c
                    i = 2*np.arange(2*K + 1 - dlt) + c
                    ab[u, i] += val
    if "Lc" in channels:
        L = A["Lc"].reshape(-1)
        nz = np.nonzero(np.abs(L) > 0)[0]
        for q in nz:
            for p in nz:
                if p >= q and p - q <= bwc:
                    ab[p - q, q] += np.conj(L[p])*L[q]
    return ab, bwc


def apply_constraint(ab, bwc, A, K, shift=10.0):
    """Replace G by P G P + shift chat chat^H, chat the normalized constraint (mean dlambda_th(a) = 0)."""
    w = np.conj(A["defect"].reshape(-1))
    supp = np.nonzero(np.abs(w) > 0)[0]
    chat = w/np.linalg.norm(w)
    lo = max(0, supp.min() - bwc)
    hi = min(ab.shape[1], supp.max() + bwc + 1)
    n = hi - lo
    Gw = np.zeros((n, n), dtype=complex)
    for u in range(bwc + 1):
        i = np.arange(lo, hi - u)
        Gw[i - lo + u, i - lo] = ab[u, i]
    Gw = np.tril(Gw) + np.conj(np.tril(Gw, -1)).T
    cw = chat[lo:hi]
    Pw = np.eye(n) - np.outer(cw, np.conj(cw))
    Gw = Pw @ Gw @ Pw + shift*np.outer(cw, np.conj(cw))
    out = ab.copy()
    for u in range(bwc + 1):
        i = np.arange(lo, hi - u)
        out[u, i] = Gw[i - lo + u, i - lo]
    return out, chat


def sub_band(ab, i0, i1):
    s = ab[:, i0:i1].copy()
    n = i1 - i0
    for u in range(s.shape[0]):
        if u > 0:
            s[u, n - u:] = 0
    return s


def band_to_sparse(ab_sub):
    from scipy.sparse import diags
    n = ab_sub.shape[1]
    offs, data = [], []
    for u in range(ab_sub.shape[0]):
        row = ab_sub[u, :n - u]
        if not np.any(row):
            continue
        offs.append(-u)
        data.append(row)
        if u > 0:
            offs.append(u)
            data.append(np.conj(row))
    return diags(data, offs, shape=(n, n), format="csc")


def smallest_eigs(ab_sub, n_eig=6):
    """Smallest eigenvalues (LAPACK banded, values only) and an eigenvector of the smallest by inverse iteration."""
    from scipy.sparse import identity
    from scipy.sparse.linalg import splu
    w = eig_banded(ab_sub, lower=True, eigvals_only=True, select="i", select_range=(0, n_eig - 1))
    S = band_to_sparse(ab_sub)
    n = S.shape[0]
    gap = max(w[2] - w[0], abs(w[0])*1e-6, 1e-30)
    mu = w[0] - 1e-3*gap
    lu = splu((S - mu*identity(n, format="csc", dtype=complex)).tocsc(), permc_spec="NATURAL")
    rng = np.random.default_rng(11)
    x = rng.normal(size=n) + 1j*rng.normal(size=n)
    x /= np.linalg.norm(x)
    for _ in range(6):
        x = lu.solve(x)
        x /= np.linalg.norm(x)
    rq = float(np.real(np.vdot(x, S @ x)))
    resid = float(np.linalg.norm(S @ x - rq*x))
    return w, x, rq, resid


def save(path, obj):
    np.savez_compressed(path, **obj)


def cmd_observe(label, d, K, chunk=512):
    t0 = time.time()
    store = {name: [] for name in CHANNELS + ("Lc", "defect", "anchor")}
    phys = {name: [] for name in ("dP_c", "dQ_c", "dlam_c", "dlam_a")}
    for start in range(0, K + 1, chunk):
        kvec = np.arange(start, min(K, start + chunk - 1) + 1)
        out = observe_chunk(kvec, d)
        for name in store:
            store[name].append(out[name])
        for name in phys:
            phys[name].append(out["phys"][name])
        print(json.dumps({"label": label, "chunk_start": int(start), "chunk_end": int(kvec[-1]),
                          "elapsed_s": time.time() - t0}), file=sys.stderr, flush=True)
    arrays = {name: np.concatenate(v, axis=0) for name, v in store.items()}
    arrays.update({"phys_" + name: np.concatenate(v, axis=0) for name, v in phys.items()})
    arrays["d"] = np.array(d)
    arrays["K"] = np.array(K)
    save(f"{SCR}/obs_{label}.npz", arrays)
    print(json.dumps({"label": label, "d": d, "K": K, "seconds": time.time() - t0}))


def load_obs(label):
    z = np.load(f"{SCR}/obs_{label}.npz")
    return {name: z[name] for name in z.files}


def cmd_gains(label, Kmax, ladder=None):
    t0 = time.time()
    raw = load_obs(label)
    d = float(raw["d"])
    A, J = tensor_full(raw, Kmax)
    ladder = ladder or [K for K in (32, 64, 128, 256, 512, 1024, 2048, 4096) if K <= Kmax]
    report = {"label": label, "d": d, "Kmax": Kmax, "ladder": ladder, "sets": {}}
    vectors = {}
    for set_name, channels in SETS.items():
        ab, bwc = banded_gramian(A, J, Kmax, channels)
        abc, chat = apply_constraint(ab, bwc, A, Kmax)
        rows = []
        for K in ladder:
            i0, i1 = 2*(Kmax - K), 2*(Kmax + K) + 2
            w, v0, rq, resid = smallest_eigs(sub_band(abc, i0, i1))
            gains = np.sqrt(np.maximum(w, 0))
            x = np.zeros(2*(2*Kmax + 1), dtype=complex)
            x[i0:i1] = v0
            xs = x.reshape(2*Kmax + 1, 2)
            kgrid = np.arange(-Kmax, Kmax + 1)
            mass = np.abs(xs)**2
            tot = mass.sum()
            dominant = int(abs(kgrid[np.argmax(mass.sum(axis=1))]))
            rows.append({"K": K, "smallest_gains": gains.tolist(), "dominant_|k|": dominant,
                         "eigvec_rayleigh_gain": math.sqrt(max(rq, 0)), "eigvec_residual": resid,
                         "P_mass": float(mass[:, 0].sum()/tot), "Q_mass": float(mass[:, 1].sum()/tot),
                         "low_mass_|k|<=16": float(mass[np.abs(kgrid) <= 16].sum()/tot),
                         "cutoff_mass_|k|>K/2": float(mass[np.abs(kgrid) > K/2].sum()/tot)})
            vectors[f"{set_name}_K{K}"] = x
        report["sets"][set_name] = rows
        print(json.dumps({"set": set_name, "elapsed_s": time.time() - t0}), file=sys.stderr, flush=True)
    # orbit-only diagonal predictor: free normalized transfer |sin(k d)| scaled as in the gains
    k = np.arange(1, Kmax + 1)
    report["free_|sin(kd)|_minima"] = {str(K): {"k": int(k[:K][np.argmin(np.abs(np.sin(k[:K]*d)))]),
                                                "value": float(np.min(np.abs(np.sin(k[:K]*d))))} for K in ladder}
    np.savez_compressed(f"{SCR}/vec_{label}.npz", **vectors)
    checks = {}
    for set_name in SETS:
        top = report["sets"][set_name][-1]
        kc = top["dominant_|k|"]
        ws = window_svd(raw, Kmax, kc, 6, set_name)
        if ws["smallest_sv_float64"] < 1e-7:
            ws = window_svd(raw, Kmax, kc, 6, set_name, use_mp=True)
        ws["global_smallest_gain"] = top["smallest_gains"][0]
        checks[set_name] = ws
    report["window_svd_checks_at_Kmax"] = checks
    report["seconds"] = time.time() - t0
    print(json.dumps(report, indent=1))


def window_svd(raw, Kmax, kc, half, set_name, use_mp=False):
    """Direct SVD of the observation matrix restricted to inputs |k -+ kc| <= half (both signs)."""
    A, J = tensor_full(raw, Kmax)
    channels = SETS[set_name]
    ks = sorted(set(list(range(kc - half, kc + half + 1)) + list(range(-kc - half, -kc + half + 1))))
    ks = [k for k in ks if abs(k) <= Kmax]
    cols = [(k, c) for k in ks for c in (0, 1)]
    rows = {}
    for name in channels:
        if name == "Lc":
            continue
        for ci, (k, c) in enumerate(cols):
            for jj in range(2*J + 1):
                m = k + jj - J
                rows.setdefault((name, m), {})[ci] = A[name][k + Kmax, c, jj]
    keys = sorted(rows)
    M = np.zeros((len(keys), len(cols)), dtype=complex)
    for ri, key in enumerate(keys):
        for ci, val in rows[key].items():
            M[ri, ci] = val
    if "Lc" in channels:
        M = np.vstack([M, np.array([[A["Lc"][k + Kmax, c] for k, c in cols]])])
    s = svd(M, compute_uv=False)
    out = {"kc": kc, "half": half, "n_inputs": len(cols), "smallest_sv_float64": float(s[-1]),
           "second_sv_float64": float(s[-2])}
    if use_mp:
        mp.mp.dps = 40
        Mm = mp.matrix([[mp.mpc(complex(v)) for v in row] for row in M])
        sv = mp.svd_c(Mm, compute_uv=False)
        out["smallest_sv_mpmath"] = mp.nstr(min(sv), 12)
    return out


def limits_for_inputs(kvec, depths=(40.0, 48.0)):
    dm = Demod(np.repeat(kvec, 2))
    Bfull = background_initial(NS)
    U0, _, _, _, anchor = initial_perturbations(dm, Bfull, kvec)
    outs = dm.evolve(Bfull, U0, 0.0, list(depths))
    res = []
    for B, U, tau in outs:
        r = tau
        # tangent limit formulas of lowvel_eval.limits_from_state with background residual rows
        Pb, Ub, Qb, Qtb, Lb = B
        E = np.exp(2*(Pb + dm.c*r))
        dP, dPt, dQ, dQt, dlam = (U[:, i] for i in range(5))
        fields = [dPt, dP - r*dPt, dQ, dlam - 2*r*(dm.c + Ub)*dPt, E*(2*dP*Qtb + dQt)]
        res.append({"tau": tau, "fields": [dm.offsets(np.fft.fft(f, axis=-1)/dm.ns) for f in fields]})
    return res, anchor, dm.J


def target_norms(x_cols, resp, anchor, J, Kmax, s_orders=(0,)):
    """Coefficients over absolute modes of the five limit responses for the direction x (columns (k, c))."""
    out = {}
    for fi, name in enumerate(le.FIELD_NAMES):
        coef = {}
        for (k, c), xv in x_cols.items():
            arr = resp[(abs(k), c)][fi]
            if k < 0:
                arr = np.conj(arr[::-1])
            for jj in range(2*J + 1):
                m = k + jj - J
                coef[m] = coef.get(m, 0) + xv*arr[jj]
            if name == "lambda_inf":
                a = anchor[(abs(k), c)]
                coef[0] = coef.get(0, 0) + xv*(np.conj(a) if k < 0 else a)
        ms = np.array(sorted(coef))
        vals = np.array([coef[m] for m in ms])
        out[name] = {f"H{s}": float(np.sqrt(np.sum((1 + ms**2.0)**s*np.abs(vals)**2))) for s in (0, 1, 2, 3)}
    return out


def cmd_limits(label, Kmax, Klist):
    t0 = time.time()
    raw = load_obs(label)
    A, J = tensor_full(raw, Kmax)
    vec = np.load(f"{SCR}/vec_{label}.npz")
    report = {"label": label, "Klist": Klist, "directions": {}}
    gram = {}
    for set_name, channels in SETS.items():
        ab, bwc = banded_gramian(A, J, Kmax, channels)
        gram[set_name] = (ab, bwc)

    def rayleigh(x, set_name):
        ab, bwc = gram[set_name]
        N = ab.shape[1]
        y = ab[0]*x
        for u in range(1, ab.shape[0]):
            y[u:] += ab[u, :N - u]*x[:N - u]
            y[:N - u] += np.conj(ab[u, :N - u])*x[u:]
        return float(np.sqrt(max(np.real(np.vdot(x, y)), 0)))

    def realify(x):
        X = x.reshape(2*Kmax + 1, 2)
        Jx = np.conj(X[::-1])
        r1 = (X + Jx).reshape(-1)
        r2 = (1j*(X - Jx)).reshape(-1)
        r = r1 if np.linalg.norm(r1) >= np.linalg.norm(r2) else r2
        return r/np.linalg.norm(r)

    directions = {}
    kgrid = np.arange(-Kmax, Kmax + 1)
    chat = np.conj(A["defect"].reshape(-1))
    chat = chat/np.linalg.norm(chat)
    for Kuse in Klist:
        for set_name in ("O1", "O2", "O3"):
            directions[f"weakest_{set_name}_K{Kuse}"] = realify(vec[f"{set_name}_K{Kuse}"])
    # single-mode along-drift (P) and transverse (Q) inputs at each resonant mode found above
    for Kuse in Klist:
        for set_name in ("O1", "O2"):
            X = vec[f"{set_name}_K{Kuse}"].reshape(2*Kmax + 1, 2)
            kr = int(abs(kgrid[np.argmax((np.abs(X)**2).sum(axis=1))]))
            for c0, cname in ((0, "P"), (1, "Q")):
                x = np.zeros((2*Kmax + 1, 2), dtype=complex)
                if kr == 0:
                    x[Kmax, c0] = 1.0
                else:
                    x[kr + Kmax, c0] = x[-kr + Kmax, c0] = 1/math.sqrt(2)
                xv = x.reshape(-1)
                xv = xv - chat*np.vdot(chat, xv)
                directions[f"resonant_{cname}_k{kr}"] = xv/np.linalg.norm(xv)
    for name, (k0, c0) in (("generic_k2_P", (2, 0)), ("generic_k2_Q", (2, 1))):
        x = np.zeros((2*Kmax + 1, 2), dtype=complex)
        x[k0 + Kmax, c0] = x[-k0 + Kmax, c0] = 1/math.sqrt(2)
        xv = x.reshape(-1)
        xv = xv - chat*np.vdot(chat, xv)
        directions[name] = xv/np.linalg.norm(xv)
    rng = np.random.default_rng(5)
    x = np.zeros((2*Kmax + 1, 2), dtype=complex)
    for k in range(0, 9):
        z = rng.normal(size=2) + 1j*rng.normal(size=2)
        x[k + Kmax] = z if k else z.real
        x[-k + Kmax] = np.conj(x[k + Kmax])
    xv = x.reshape(-1)
    xv = xv - chat*np.vdot(chat, xv)
    directions["generic_random_k<=8"] = xv/np.linalg.norm(xv)
    needed = set()
    supports = {}
    for name, x in directions.items():
        X = x.reshape(2*Kmax + 1, 2)
        mass = np.abs(X)**2
        keep = np.nonzero(mass.sum(axis=1) > 1e-10*mass.sum())[0]
        supports[name] = [(int(kgrid[i]), c) for i in keep for c in (0, 1)]
        for k, c in supports[name]:
            needed.add(abs(k))
    needed = sorted(needed)
    resp, anch = {}, {}
    for start in range(0, len(needed), 64):
        kvec = np.array(needed[start:start + 64])
        res, anchor, Jd = limits_for_inputs(kvec)
        for idx, k in enumerate(kvec):
            for c in (0, 1):
                resp[(int(k), c)] = [f[2*idx + c] for f in res[-1]["fields"]]
                resp[("d40", int(k), c)] = [f[2*idx + c] for f in res[0]["fields"]]
                anch[(int(k), c)] = anchor[2*idx + c]
        print(json.dumps({"limits_chunk": int(start), "elapsed_s": time.time() - t0}), file=sys.stderr, flush=True)
    for name, x in directions.items():
        X = x.reshape(2*Kmax + 1, 2)
        cols = {(int(kgrid[i]), c): X[i, c] for i in range(2*Kmax + 1) for c in (0, 1) if abs(X[i, c]) > 0}
        cols = {kc: v for kc, v in cols.items() if (abs(kc[0]), kc[1]) in resp}
        tn = target_norms(cols, resp, anch, Jd, Kmax)
        resp40 = {(k, c): resp[("d40", k, c)] for (k, c) in [(abs(a), b) for a, b in cols]}
        tn40 = target_norms(cols, resp40, anch, Jd, Kmax)
        mass = np.abs(X)**2
        gains = {s: rayleigh(x, s) for s in SETS}
        kept = sum(abs(v)**2 for v in cols.values())
        report["directions"][name] = {
            "dominant_|k|": int(abs(kgrid[np.argmax(mass.sum(axis=1))])),
            "mass_kept_in_limit_evaluation": float(kept), "constraint_defect": float(abs(np.vdot(chat, x))),
            "P_mass": float(mass[:, 0].sum()), "Q_mass": float(mass[:, 1].sum()),
            "gains": gains, "sensitivities_L2": {f: tn[f]["H0"] for f in le.FIELD_NAMES},
            "sensitivities_theorem_norms": {f: tn[f][f"H{o}"] for f, o in zip(le.FIELD_NAMES, le.theorem_orders(3))},
            "depth40_vs_48_rel": {f: abs(tn40[f]["H0"] - tn[f]["H0"])/max(tn[f]["H0"], 1e-300) for f in le.FIELD_NAMES},
            "Omega_L2": {s: {f: tn[f]["H0"]/max(gains[s], 1e-300) for f in le.FIELD_NAMES} for s in SETS}}
    report["seconds"] = time.time() - t0
    print(json.dumps(report, indent=1))


def cmd_validate():
    """Demodulated solver against the full evaluator (TauSolver tangent) and its own refinements."""
    t0 = time.time()
    out = {"cases": []}
    n = 128
    d = DELAYS["d1"]
    tau_c = -math.log(1 + d)
    kv = [0, 1, 2, 3, 7, 16, 32]
    obs = observe_chunk(np.array(kv), d)
    lim, anchor, J = limits_for_inputs(np.array(kv), depths=(48.0,))
    th = 2*np.pi*np.arange(n)/n
    y0b = background_initial(n)
    solver = le.TauSolver(n, c=SPEED)
    for idx, k in enumerate(kv):
        for comp in (0, 1):
            fdir = np.cos(k*th)
            direction = (0*th, -A0*fdir if comp == 0 else 0*th, 0*th,
                         -A0*np.exp(-y0b[0])*fdir if comp == 1 else 0*th)
            y0, info = le.initial_state(solver.sp, y0b[0], y0b[1], y0b[2], y0b[3], direction=direction)
            (yc,), _ = solver.evolve(0.0, y0, [tau_c])
            full = {"dP_c": yc[5], "dQ_c": yc[7], "dlam_c": yc[9], "dlam_a": y0[9]}
            run = le.run_limits(le.TauSolver(n, c=SPEED), 0.0, y0b[0], y0b[1], y0b[2], y0b[3], [48.0],
                                direction=direction)
            fl = run["response"][0]
            errs = {}
            # demodulated combination for cos(k th) = (e^{ik th} + e^{-ik th})/2
            for name in ("dP_c", "dQ_c", "dlam_c", "dlam_a"):
                arr = obs["phys"][name][2*idx + comp]
                coef = np.zeros(n, dtype=complex)
                for jj in range(2*J + 1):
                    m = k + jj - J
                    coef[m % n] += arr[jj]/2
                    coef[(-m) % n] += np.conj(arr[jj])/2
                if name == "dlam_a" or name == "dlam_c":
                    coef[0] += np.real(obs["anchor"][2*idx + comp])
                demod_grid = np.real(np.fft.ifft(coef*n))
                errs[name] = float(np.max(np.abs(demod_grid - full[name]))/max(np.max(np.abs(full[name])), 1e-300))
            for fi, name in enumerate(le.FIELD_NAMES):
                arr = lim[0]["fields"][fi][2*idx + comp]
                coef = np.zeros(n, dtype=complex)
                for jj in range(2*J + 1):
                    m = k + jj - J
                    coef[m % n] += arr[jj]/2
                    coef[(-m) % n] += np.conj(arr[jj])/2
                if name == "lambda_inf":
                    coef[0] += np.real(anchor[2*idx + comp])
                demod_grid = np.real(np.fft.ifft(coef*n))
                errs["limit_" + name] = float(np.max(np.abs(demod_grid - fl[fi]))/max(np.max(np.abs(fl[fi])), 1e-300))
            out["cases"].append({"k": k, "comp": comp, "rel_errors": errs})
    out["max_rel_error"] = max(max(c["rel_errors"].values()) for c in out["cases"])
    # refinement: halved step and 32 angles at a large mode
    kbig = np.array([4096, 1885, 157])
    base = observe_chunk(kbig, d)
    half = observe_chunk(kbig, d, cfl=0.5)
    wide = observe_chunk(kbig, d, ns=32)   # same steps: kmax = max k + 8 for any ns
    out["refinement"] = {}
    for name in ("OP", "OQ", "Ra", "Rc", "Hc"):
        b = base[name]
        h = half[name]
        Jw = (wide[name].shape[-1] - 1)//2
        w_ = wide[name][:, Jw - 8:Jw + 9]
        scale = max(np.max(np.abs(b)), 1e-300)
        out["refinement"][name] = {"half_step": float(np.max(np.abs(b - h))/scale),
                                   "ns32_vs_24": float(np.max(np.abs(b - w_))/scale)}
    out["seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "validate":
        cmd_validate()
    elif cmd == "observe":
        label = sys.argv[2]
        d = node_delay(32) if sys.argv[3] == "node32" else DELAYS.get(sys.argv[3], None) or float(sys.argv[3])
        cmd_observe(label, d, int(sys.argv[4]))
    elif cmd == "gains":
        cmd_gains(sys.argv[2], int(sys.argv[3]))
    elif cmd == "limits":
        cmd_limits(sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")])
