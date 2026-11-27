#!/usr/bin/env python3
"""Build claim_source_table.json and CLAIM_SOURCE_TABLE.md from the audit data below.

Usage: python3 -I build_claim_table.py <outdir>
All statements about sources are paraphrases. Line numbers refer to the clone at
136049f before the proposed patch; "after" names the edit in CHANGE_REQUESTS.md.
"""
import json
import os
import sys

DATE = "2026-11-25"
REPO_HEAD = "136049f08c01fb8961fef21e3b731c1c44899a40"
PARENT = "research/2026-11-25_snapshot_observability/extensions/2026-11-25_nonlinear_snapshot_obstructions"
CI = PARENT + "/continued_investigation"

# ---------------------------------------------------------------- sources
# access: full = primary text read at the cited locator; abstract = abstract or
# introduction only; metadata = bibliographic record only; inaccessible.
S = {
 "wangicm": dict(cite="G. Wang, Geometric Characteristics of Observable Regions, Proc. ICM 2026, Vol. 7 (Invited Lectures, Sections 15-20), SIAM, 2026, pp. 249-266",
                 id="doi:10.1137/25M1800809", access="metadata+abstract+reference list; full text inaccessible (HTTP 403)",
                 in_master="no (added by E1)"),
 "wwz": dict(cite="G. Wang, M. Wang, Y. Zhang, Observability and unique continuation inequalities for the Schroedinger equation, J. Eur. Math. Soc. 21 (2019) 3513-3572",
             id="arXiv:1606.05861; doi:10.4171/jems/908", access="full (Thm 1.1 and remarks)", in_master="no (added by E1)"),
 "clw": dict(cite="Y. Cui, C. Laurent, Z. Wang, On the observability inequality of coupled wave equations: the case without boundary, ESAIM COCV 26 (2020) 14",
             id="arXiv:1810.00512v3; doi:10.1051/cocv/2020004", access="full (Thms 1.1-1.4, 2.1; Secs 1.4, 2.1)", in_master="yes"),
 "dlr": dict(cite="B. Dehman, J. Le Rousseau, M. Leautaud, Controllability of two coupled wave equations on a compact manifold, ARMA 211 (2014) 113-187",
             id="doi:10.1007/s00205-013-0670-4", access="metadata; content as summarized in CLW Secs 1.2, 1.4 (not on arXiv; not read)", in_master="yes"),
 "nwx": dict(cite="J. Niu, M. Wang, S. Xiang, Symmetry conditions for spacetime observability of wave equations on the torus",
             id="arXiv:2512.09873v2", access="full (Def. 1.1, Thms 1.3-1.4, Sec. 2)", in_master="no (added by E2, E8)"),
 "szijarto": dict(cite="A. Szijarto, J. Hegedus, Observation problems posed for the Klein-Gordon equation, EJQTDE 2012, No. 7, 1-13",
                  id="doi:10.14232/ejqtde.2012.1.7", access="full (Thms 1-4, pp. 3-4)", in_master="no (added by E1, E6)"),
 "vest": dict(cite="A. Vest, Observation of vibrating systems at different time instants, EJQTDE 2014, No. 14, 1-15",
              id="arXiv:1305.6461; doi:10.14232/ejqtde.2014.1.14", access="full (Prop. 3.1, Thms 3.3, 4.1, 5.1, 5.3)", in_master="yes"),
 "cssw": dict(cite="J. Christensen, F. Gonzalez, T. Kakehi, J. Wang, The snapshot problem for the wave equation, Adv. Math. 444 (2024) 109629",
              id="arXiv:2308.12208; doi:10.1016/j.aim.2024.109629", access="full introduction and statements (Secs 2-3, Thms 5.4, 5.6)", in_master="yes"),
 "epd": dict(cite="J. Wang, T. Kakehi, F. Gonzalez, J. Christensen, The snapshot problem for the Euler-Poisson-Darboux equation",
             id="arXiv:2507.13257", access="full skim (Secs 1-2, Thms 6.1, 6.4, 6.5)", in_master="no (related only; not added)"),
 "bourginduffin": dict(cite="D. G. Bourgin, R. Duffin, The Dirichlet problem for the vibrating string equation, Bull. AMS 45 (1939) 851-858",
                       id="doi:10.1090/S0002-9904-1939-07103-6", access="full (Thm 1 and footnote)", in_master="no (added by E1, E4)"),
 "john1941": dict(cite="F. John, The Dirichlet problem for a hyperbolic equation, Amer. J. Math. 63 (1941) 141-154",
                  id="doi:10.2307/2371285", access="metadata only (not accessed)", in_master="no"),
 "bartnikfodor": dict(cite="R. Bartnik, G. Fodor, On the restricted validity of the thin sandwich conjecture, Phys. Rev. D 48 (1993) 3596-3599",
                      id="arXiv:gr-qc/9304004; doi:10.1103/PhysRevD.48.3596", access="full (introduction; concluding remarks)", in_master="no (added by E1, E4)"),
 "omurchadha": dict(cite="N. O Murchadha, K. Roszkowski, Embedding spherical spacelike slices in a Schwarzschild solution, Class. Quantum Grav. 23 (2006) 539-547",
                    id="arXiv:gr-qc/0307050; doi:10.1088/0264-9381/23/2/017", access="full (abstract, Sec. VI)", in_master="no (added by E1, E4)"),
 "li": dict(cite="W. Li, Scattering towards the singularity for the wave equation and the linearized Einstein-scalar field system in Kasner spacetimes",
            id="arXiv:2401.08437", access="full (Thm 1.3 and remarks, Sec. 1.4)", in_master="yes"),
 "ringstromavtd": dict(cite="H. Ringstroem, Asymptotic expansions close to the singularity in Gowdy spacetimes, CQG 21 (2004) S305-S322",
                       id="arXiv:gr-qc/0303051; doi:10.1088/0264-9381/21/3/019", access="full (Thm 1)", in_master="yes"),
 "libounces": dict(cite="W. Li, BKL bounces outside homogeneity: Gowdy symmetric spacetimes", id="arXiv:2408.12427",
                   access="not re-read; historical matrix locator Thm 1.0, Eqs. (1.11)-(1.13)", in_master="yes"),
 "ringstrom": dict(cite="H. Ringstroem, On a wave map equation arising in general relativity, CPAM 57 (2004) 657-703",
                   id="doi:10.1002/cpa.20015", access="not re-read (formulation citation)", in_master="yes"),
 "kr": dict(cite="S. Kichenassamy, A. D. Rendall, Analytic description of singularities in Gowdy spacetimes, CQG 15 (1998) 1339-1355",
            id="arXiv:1709.09710", access="full text searched for the asymptotic momentum constraint", in_master="no"),
 "berger": dict(cite="B. K. Berger, V. Moncrief, Numerical investigation of cosmological singularities, PRD 48 (1993) 4676-4687",
                id="arXiv:gr-qc/9307032", access="locator checked (Sec. IV, Eq. (3.19))", in_master="yes"),
 "rw": dict(cite="A. D. Rendall, M. Weaver, Manufacture of Gowdy spacetimes with spikes, CQG 18 (2001) 2959-2976",
            id="arXiv:gr-qc/0103102", access="locator checked (Sec. 2, Eq. (7))", in_master="yes"),
 "lim": dict(cite="W. C. Lim, New explicit spike solutions - non-local component of the generalized Mixmaster attractor, CQG 25 (2008) 045014",
             id="arXiv:0710.0628v2", access="locator checked (Eq. (22))", in_master="yes"),
 "rendall-twisted": dict(cite="A. D. Rendall, Dynamics of solutions of the Einstein equations with twisted Gowdy symmetry, J. Geom. Phys. 62 (2012) 569-577",
                         id="arXiv:1011.2317; doi:10.1016/j.geomphys.2011.04.016", access="locator checked (Sec. 3)", in_master="yes"),
 "grubisic": dict(cite="B. Grubisic, V. Moncrief, Asymptotic behavior of the T3 x R Gowdy space-times, PRD 47 (1993) 2371-2382",
                  id="arXiv:gr-qc/9209006", access="locator checked (circular loop spacetimes defined)", in_master="yes"),
 "amorim": dict(cite="P. Amorim, C. Bernardi, P. G. LeFloch, Computing Gowdy spacetimes via spectral evolution in future and past directions, CQG 26 (2009) 025007",
                id="arXiv:0811.1266", access="not re-read; historical matrix (Secs 2-3, 4.1-4.2.5)", in_master="yes"),
 "ckx": dict(cite="J.-M. Coron, J. Krieger, S. Xiang, Wave maps from circle to Riemannian manifold: global controllability is equivalent to homotopy",
             id="arXiv:2509.12779", access="abstract", in_master="no (added by E2)"),
 "kx": dict(cite="J. Krieger, S. Xiang, Semi-global controllability of a geometric wave equation, PAMQ 20 (2024)", id="arXiv:2205.00915; doi:10.4310/PAMQ.2024.v20.n4.a9",
            access="abstract", in_master="no"),
 "akm": dict(cite="F. Ammar Khodja, Y. Mokhtari, Boundary controllability of two coupled wave equations with space-time first-order coupling in 1-D, J. Evol. Equ. 22 (2022)",
             id="arXiv:2104.08960; doi:10.1007/s00028-022-00790-x", access="introduction and statements", in_master="no"),
 "cindea": dict(cite="N. Cindea, A. Imperiale, P. Moireau, Data assimilation of time under-sampled measurements using observers, the wave-like equation example, COCV 21 (2015) 635-669",
                id="doi:10.1051/cocv/2014042", access="abstract", in_master="yes"),
 "aldroubi": dict(cite="A. Aldroubi, C. Cabrelli, U. Molter, S. Tang, Dynamical sampling, ACHA 42 (2017) 378-401",
                  id="arXiv:1409.8333", access="abstract and introduction", in_master="yes"),
 "twx": dict(cite="E. Trelat, G. Wang, Y. Xu, Characterization by observability inequalities of controllability and stabilization properties, Pure Appl. Anal. 2 (2020) 93",
             id="arXiv:1811.01543; doi:10.2140/paa.2020.2.93", access="abstract", in_master="no"),
 "qinwang": dict(cite="S. Qin, G. Wang, Controllability of impulse controlled systems of heat equations coupled by constant matrices, JDE (2017)",
                 id="arXiv:1701.05717; doi:10.1016/j.jde.2017.07.018", access="abstract", in_master="no"),
 "lwy": dict(cite="H. Liu, G. Wang, H. Yu, Stabilizability of linear systems with discrete observation mode", id="arXiv:2208.12728",
             access="abstract", in_master="no"),
 "mwz": dict(cite="L. Ma, G. Wang, Y. Zhang, Sampling observability for heat equations with memory", id="arXiv:2411.14382; doi:10.1137/24M1712151",
             access="abstract", in_master="no"),
 "hww": dict(cite="S. Huang, G. Wang, M. Wang, Observable sets, potentials and Schroedinger equations, CMP (2022)", id="arXiv:2003.11263; doi:10.1007/s00220-022-04454-2",
             access="abstract", in_master="no"),
 "xiang": dict(cite="S. Xiang (2610.31477); J. Niu, S. Xiang (2610.35610); B. Huang, S. Xiang (2609.27507): spacetime observability of waves",
               id="arXiv:2610.31477; arXiv:2610.35610; arXiv:2609.27507", access="introductions (citing passages of the Wang survey); abstract for 2609.27507",
               in_master="no"),
 "benaissa": dict(cite="A. Ben Aissa, W. Zouhair, Qualitative properties for the 1-D impulsive wave equation: controllability and observability, Quaest. Math. (2021)",
                  id="doi:10.2989/16073606.2021.1940346", access="abstract", in_master="no"),
 "giulini": dict(cite="D. Giulini, Dynamical and Hamiltonian formulation of General Relativity (lecture notes)", id="arXiv:1505.01403",
                 access="full text searched: thin sandwich only", in_master="no"),
 "bsw": dict(cite="R. F. Baierlein, D. H. Sharp, J. A. Wheeler, Three-dimensional geometry as carrier of information about time, Phys. Rev. 126 (1962) 1864",
             id="doi:10.1103/PhysRev.126.1864", access="metadata only", in_master="no"),
 "foxpucci": dict(cite="D. W. Fox, C. Pucci, The Dirichlet problem for the wave equation, Ann. Mat. Pura Appl. 46 (1958) 155-182",
                  id="doi:10.1007/BF02412914", access="metadata only", in_master="no"),
 "bourgin1940": dict(cite="D. G. Bourgin, The Dirichlet problem for the damped wave equation, Duke Math. J. 7 (1940) 97-120",
                     id="doi:10.1215/S0012-7094-40-00706-2", access="metadata only", in_master="no"),
 "pwx": dict(cite="K. D. Phung, G. Wang, Y. Xu, Impulse output rapid stabilization for heat equations, JDE (2017)", id="arXiv:1611.10075",
             access="abstract", in_master="no"),
 "dirac": dict(cite="M. Niedermaier, M. Sedighi Jafari, Dirac observables for Gowdy cosmologies regular at the big bang (SIGMA 2026)", id="arXiv:2602.03663",
               access="title and abstract in search results; historical matrix", in_master="no"),
 "old": dict(cite="R. Bibb, Boundary-State Sufficiency in Gowdy Cosmology (Zenodo preprint 2026; August E1 manuscript)", id="doi:10.5281/zenodo.21959052",
             access="repo root PAPER_E1_* and CQG_* files; CORRECTION_LEDGER.md", in_master="yes"),
 "dlmf": dict(cite="NIST DLMF Sec. 10.17", id="https://dlmf.nist.gov/10.17", access="not re-checked (standard reference)", in_master="yes"),
}

# Prior rows: (source, locator, overlap, difference, annotated_before, annotated_after)
def P(src, loc, overlap, diff, before, after=""):
    return dict(source=src, identifier=S[src]["id"], locator=loc, overlap=overlap,
                difference=diff, annotated_before=before, annotated_after=after or "unchanged")

NA = "not annotated"
CLW_STRUCT = P("clw", "Thms 1.1, 1.3 (Gramian (1.10)); Thms 1.4, 2.1 (half-wave transport)",
               "high-frequency observability of first-order-coupled waves reduced to the polarization ODE along rays; criterion = positivity of its Gramian",
               "observation is time-integrated through a control window; no two-instant observation, no metric channel, no rational/irrational ray-hop structure",
               "only CI/finite_time_observability.tex l.75-78 ('related to', no locator)", "E2 (intro), E7, E9")
NWX_CANCEL = P("nwx", "Def. 1.1, Thm 1.4",
               "failure of observability despite ray coverage when the two characteristic components cancel on the observation set (1-D torus)",
               "scalar free wave, positive-measure space-time observation of u_t; no time slices, no polarization or metric channel",
               NA, "E2, E8")
SH_RATIONAL = P("szijarto", "Thm 1, p. 3-4",
                "two instants at a rational gap with no vanishing modal transfer determine Cauchy data with a one-derivative loss (Klein-Gordon string)",
                "constant potential, Dirichlet string; here the EPD potential 1/(4t^2) is time dependent, periodic circle with zero mode, explicit placement",
                NA, "E1, E6")
VEST_DIOPH = P("vest", "Prop. 3.1, Thm 3.3 (two instants), Thm 4.1 (more instants), Thms 5.1, 5.3 (loaded string)",
               "two-instant observability of strings governed by Diophantine properties of the gap; loss of at least one derivative with two instants",
               "scalar strings with constant coefficients; no coupled channels, no Gowdy damping, no nonlinear geodesic-image class",
               "CI/finite_time_observability.tex l.67-68 (with cssw), no locator", "E1, E5, E6, E10, E11")
BD_DIRICHLET = P("bourginduffin", "Thm 1 and its footnote",
                 "string with data at two times (two photographs): uniqueness iff the gap is not a rational multiple of the travel time",
                 "free string on an interval; scalar; qualitative uniqueness only",
                 NA, "E1, E4")
CSSW_SNAP = P("cssw", "Secs 2-3 (two and three snapshots on R^n), Thms 5.4, 5.6 (sphere)",
              "two snapshots never determine a free wave on R^n; three snapshots and small denominators; two snapshots on spheres unique iff non-Liouville gap",
              "free (shifted) wave equations on R^n, symmetric spaces, spheres; scalar; no damping 1/t, no coupling",
              "CI/finite_time_observability.tex l.67-68, no locator", "E1, E5")
THICK = P("bartnikfodor", "introduction (statement of Wheeler's thick and thin sandwich conjectures); conclusion (a restricted thick form may hold)",
          "the question whether two 3-metrics determine the vacuum spacetime between them",
          "general, unsymmetric, no time function or marking fixed; no theorem on the thick form",
          NA, "E1, E4")
OMR = P("omurchadha", "Sec. VI",
        "explicit vacuum counterexample to thick-sandwich uniqueness: two spherical 3-geometries embed in every Schwarzschild solution of large mass",
        "spherical symmetry, nonuniqueness through different masses and slicings; Gowdy areal time and marking fixed here; no stability question",
        NA, "E1, E4")

claims = []
def C(cid, kind, label, file, lines, claim, setting, priors, verdict, notes=""):
    claims.append(dict(id=cid, kind=kind, label=label, file=file, lines=lines, claim=claim,
                       setting=setting, priors=priors, verdict=verdict, notes=notes))

M = CI + "/finite_time_observability.tex"

# ---------------------------------------------------------------- abstract
C("A1", "abstract", "", M, "27-30", "Homogeneous vacuum data with speed <= V: the mixed record is injective iff V log(b/a) <= h* = 2.399357...",
  "obs (P(a),Q(a),Q_t(a),P(b)); unknown P_t(a) at fixed q; homogeneous data; uniform Lipschitz in P(b)",
  [P("lim", "Eq. (22)", "explicit homogeneous orbits as hyperbolic geodesics", "no observation-map or fold analysis", "CI/finite_time_observability.tex l.98-99", )],
  "no prior found for the threshold; geodesic ingredient attributed", "see T01")
C("A2", "abstract", "", M, "30-33", "Exact inhomogeneous collisions match both induced metrics and the known velocity component at resonant slices, also at rank two.",
  "obs: induced metrics at a,b and Q_t(a),Q_t(b); unknown P_t(a); smooth periodic vacuum Gowdy, marked",
  [THICK, OMR, BD_DIRICHLET,
   P("berger", "Secs III-IV, Eq. (3.19)", "geodesic-image (pseudo-unpolarized) construction", "used as code tests, not for observation", PARENT + "/exact_inhomogeneous.tex l.4-5"),
   P("rw", "Sec. 2, Eq. (7)", "Gowdy-to-Ernst transformation", "no matched-observation use", PARENT + "/rank_two.tex l.7")],
  "partly anticipated in kind (thick-sandwich nonuniqueness known in spherical symmetry; scalar two-time Dirichlet nonuniqueness classical); no prior found for the Gowdy statement",
  "see T04, T07")
C("A3", "abstract", "", M, "33-35", "For the rank-two pairs a suitably placed full orbit snapshot gives a local Lipschitz inverse.",
  "obs: initial P,Q,Q_t, full orbit fields at c=a+pi/L; unknown P_t(a); H^s velocity, H^{s+1} snapshot",
  [CLW_STRUCT, SH_RATIONAL], "no prior found for the statement; structure partly inherited", "see T16")
C("A4", "abstract", "", M, "35-37", "Relative parallel transport along the two null directions explains the gain and gives stable fixed-slice recovery near inhomogeneous backgrounds.",
  "obs: full orbit snapshot(s) plus finitely many early low modes; unknown P_t(a); H^s / H^{s+1}",
  [CLW_STRUCT, P("dlr", "main theorem as summarized in CLW Sec. 1.4", "observability of two coupled waves through one component", "zero-order cascade coupling, control window", "CI/finite_time_observability.tex l.75-78", "E2")],
  "structure inherited (CLW); time-discrete cover condition new as found", "see T13-T15")
C("A5", "abstract", "", M, "37-38", "Closed ray transports give a separate criterion when neither velocity is supplied.",
  "obs: two full orbit snapshots and anchor; unknown both velocities; energy norms",
  [CLW_STRUCT, NWX_CANCEL], "no prior found for the time-discrete holonomy test", "see T19-T21")
C("A6", "abstract", "", M, "39-40", "The metric gradient can restore an energy estimate at irrational gaps where orbit fields alone fail.",
  "obs: two induced metrics (orbit fields and lambda_theta); unknown both velocities; H^s velocity",
  [CLW_STRUCT, THICK], "Gramian form inherited; momentum-constraint channel and two-slice statement new as found", "see T22, T23, P2, P3")
C("A7", "abstract", "", M, "41-42", "In an open low-velocity regime the regular-time inverse determines a Lipschitz asymptotic state.",
  "obs: finite-slice data of T13/T14; targets (v,p,q,lambda_inf,Pi_inf); Sobolev Lipschitz",
  [P("ringstromavtd", "Thm 1", "existence of asymptotic expansions under low-velocity smallness at a fixed time", "no Lipschitz difference estimate in H^s and no composition with a finite-observation inverse", CI + "/low_velocity_tail.tex l.8-10 (bundled cite, no locator)"),
   P("libounces", "Thm 1.0 (per historical matrix)", "low-velocity expansions", "not re-read", CI + "/low_velocity_tail.tex l.8-10")],
  "partly anticipated (existence of the asymptotic state); quantitative composition new as found", "see T24, T25")
C("A8", "abstract", "", M, "43-45", "Identical measured metrics can hide differences in the leading speed or, at equal speed, in the limiting metric potential.",
  "obs: induced metrics and Q_t at two regular slices; targets: asymptotic speed and mean limiting potential",
  [P("rw", "Sec. 2, Eq. (7)", "transformation used to build the pair", "no asymptotic-observable comparison", PARENT + "/rank_two.tex l.7")],
  "no prior found", "see T10, T11")
C("A9", "abstract", "", M, "45-47", "A frequency-assigned record is stable uniformly in bandwidth on short windows of nonlinear evolution.",
  "obs: one Fourier coefficient of P per mode at an assigned delay; unknown P_t(a) (or both); weighted H^s",
  [P("aldroubi", "abstract, Sec. 1", "trading time samples for spatial samples of an evolving signal", "linear discrete-time operator, spatial subsampling; not per-mode time assignment for a nonlinear PDE", "CI/finite_time_observability.tex l.71-73"),
   P("cindea", "abstract", "wave data available only at sampled times; observer error estimates", "spatially restricted measurements, linear observers", "CI/finite_time_observability.tex l.71-73"),
   VEST_DIOPH],
  "no prior found for the stated estimate; scalar Diophantine limit (P4) parallels Vest", "see T26, P4")
C("A10", "abstract", "", M, "47-49", "For the archived spike-region restart, a finite-grid nonlinear contraction from the original secant is certified.",
  "obs: archived CBE3b tape at tau=18,16; unknown P_tau(18); centered-stencil ODE; sup norm",
  [P("old", "E1 manuscript and archive", "same archive and record", "E1 measured a secant failure; the certificate is new evidence about that decoder", "CI/finite_time_observability.tex l.62-66")],
  "internal (E1 lineage); no external prior relevant", "CORRECTION_LEDGER rows 2-3, 7")
C("A11", "abstract", "", M, "49-51", "Polarized Einstein-scalar: sharp logarithmic regularity threshold for the limiting metric modulus from two field snapshots and one anchor.",
  "obs: P and phi at t=a,b plus lambda(a,0); target c_lambda; weighted H^2_alpha",
  [P("li", "Thm 1.3 (scattering isomorphism, half-derivative gain, log(T_*) space) and Sec. 1.4 (Bessel modes)",
     "logarithmic intercept correction and the sharp linear Cauchy-to-asymptotic regularity", "linear field data at one regular time; no two-snapshot input, no quadratic metric modulus, no point/average distinction",
     CI + "/metric_modulus.tex l.8-10", "E12 states the inherited linear part")],
  "partly anticipated (linear part); nonlinear pointwise threshold new as found", "see T28, T29")

# ---------------------------------------------------------------- introduction
C("I1", "intro", "", M, "55-61", "A finite-window slope/intercept record is algebraically equivalent to O_0=(P(a),Q(a),Q_t(a),P(b)).",
  "algebraic identity", [P("old", "E1 record", "same tuple", "E1 treated the secant failure as information loss", "CI/finite_time_observability.tex l.63")],
  "internal; corrected relative to E1", "CORRECTION_LEDGER row 2")
C("I2", "intro", "", M, "62-63", "The original study measured a large error when P_tau(a) was replaced by a secant.",
  "E1 numerical", [P("old", "E1 Secs 3, 5", "same measurement", "none", "CI/finite_time_observability.tex l.63")],
  "internal citation present", "CORRECTION_LEDGER row 3 (0.82215 is decoder evidence)")
C("I3", "intro", "", M, "64-65", "A later PDE solve over the window recovered the tested spike-region history from the same data.",
  "internal numerical", [], "internal; supported by certified_archive.tex", "CORRECTION_LEDGER rows 2, 7")
C("I4", "intro", "", M, "67-68", "Two-time observation and small-denominator results for scalar waves give a comparison.",
  "scalar waves, two instants", [VEST_DIOPH, CSSW_SNAP, BD_DIRICHLET, SH_RATIONAL],
  "annotated but the original sources (Bourgin-Duffin 1939; Szijarto-Hegedus 2012) are missing", "E1 adds them with locators")
C("I5", "intro", "", M, "68-69", "Gowdy forward and backward computation is established.",
  "numerical relativity", [P("amorim", "Secs 2-3, 4.1-4.2.5 (historical matrix)", "two-direction Gowdy evolution", "no observation-map analysis", "CI/finite_time_observability.tex l.69")],
  "attributed", "")
C("I6", "intro", "", M, "70-74", "The sampling construction relates to dynamical sampling and discrete-time wave data assimilation.",
  "sampling", [P("aldroubi", "abstract", "time-space sampling trade-off", "linear, spatial subsampling", "CI/finite_time_observability.tex l.73"),
               P("cindea", "abstract", "time under-sampled wave data", "observer design, restricted space", "CI/finite_time_observability.tex l.73")],
  "attributed", "")
C("I7", "intro", "", M, "75-78", "The null-transport argument is related to geometric-optics observability for coupled waves, with snapshots instead of a control window.",
  "coupled waves", [CLW_STRUCT, NWX_CANCEL, P("ckx", "abstract", "control of 1+1 wave maps from the circle", "compact targets, control rather than two-slice observation", NA, "E2")],
  "attribution vague: no locator and no statement of what is inherited (question (b))", "E2, E7, E9")
C("I8", "intro", "", M, "80-100", "Wave-map form, constraints in the positive-lambda_tau convention, homogeneous geodesics are standard.",
  "conventions", [P("amorim", "Eqs. (1.2)-(1.3) (historical matrix)", "constraint convention", "none", "CI/finite_time_observability.tex l.92"),
                  P("ringstrom", "formulation", "wave map to the hyperbolic plane", "none", "CI/finite_time_observability.tex l.99"),
                  P("lim", "Eq. (22)", "explicit geodesic orbits", "none", "CI/finite_time_observability.tex l.99")],
  "attributed; Lim Eq. (22) locator verified", "")
C("I9", "intro (missing)", "", M, "66 (after)", "Implicit framing: whether two induced metrics determine the vacuum history.",
  "two 3-metrics, vacuum", [THICK, OMR, P("bsw", "metadata", "thin-sandwich origin (g and its time derivative)", "infinitesimal sandwich; in areal Gowdy gauge the time derivative gives the velocities directly", NA, "not added")],
  "thick-sandwich problem nowhere mentioned in the master or its inputs", "E1, E4")
C("I10", "intro (missing)", "", M, "68 (after)", "Implicit framing: observation at finitely many time instants as a control-theory notion.",
  "control theory", [P("wwz", "Thm 1.1", "observability inequality at two time points; dual to impulse control at two instants", "free Schroedinger on R^n, observation outside balls; dispersive, no waves", NA, "E1"),
                     P("wangicm", "abstract; reference list", "survey of geometric characteristics of observable regions for several observability inequalities, incl. two-time-point ones (by its reference list)", "survey; its reference list contains no two-instant wave result and no CLW", NA, "E1"),
                     P("lwy", "abstract", "weak observability inequalities with discrete-time observation characterize stabilizability", "abstract linear systems", NA),
                     P("qinwang", "abstract", "impulse control at n instants for coupled heat systems, Kalman condition, instants within d_A = min pi/|Im lambda|", "parabolic; finite-dimensional coupling", NA)],
  "Wang survey cited only in the November review, not in the master (question (a))", "E1")

# ---------------------------------------------------------------- theorem-like statements
C("T01", "theorem", "th:threshold", M, "120-133", "Homogeneous threshold h* tanh(h*/2)=2; injective iff V l <= h*; Lipschitz below; two preimages above the minimum when q != 0.",
  "homogeneous data; O_0; unknown g at fixed q; scalar",
  [P("lim", "Eq. (22)", "semicircle parametrization of homogeneous orbits", "no observation analysis", "CI/finite_time_observability.tex l.98-99")],
  "no prior found", "Jacobi-field computation on H^2 is elementary; fold appears specific to this record")
C("T02", "theorem", "th:fourier", M, "263-275", "Linearized: |T_k| ~ k^-3 on resonant multiples (three-derivative loss); Q(b) or lambda(b) restores one-derivative loss.",
  "linearized about homogeneous background; obs P(b) (+Q(b) or lambda(b)); unknown dP_t(a)/k",
  [P("dlmf", "Sec. 10.17", "Hankel expansions", "none", "CI/finite_time_observability.tex l.290"), SH_RATIONAL, VEST_DIOPH],
  "no prior found for the two-channel cancellation; the restored one-derivative loss is the scalar rational-gap mechanism", "")
C("T03", "proposition", "(unlabeled)", M, "360-369", "At a resonant mode the two-metric map has no pairwise local inverse with Hoelder exponent > 1/3; cubic separation.",
  "obs two induced metrics + Q_t(a); unknown P_t(a); Hoelder", [], "no prior found; method (order of first nonvanishing term) standard", "")
C("T04", "theorem", "th:exact-inhomogeneous", PARENT + "/exact_inhomogeneous.tex", "35-44",
  "For every ratio R there are distinct smooth inhomogeneous vacuum Gowdy solutions with identical induced metrics and Q_t at both times, identical lambda, different P_t(a).",
  "obs induced metrics + Q_t at a,b; unknown P_t(a); smooth periodic, marked",
  [THICK, OMR, BD_DIRICHLET,
   P("berger", "Secs III-IV, Eq. (3.19)", "geodesic images", "no observation use", PARENT + "/exact_inhomogeneous.tex l.4-5"),
   P("epd", "Thms 6.1, 6.4, 6.5", "Bessel-type small denominators in a two-snapshot EPD problem", "R^n with n>=2, solutions even in t, single unknown function; not the circle or regular-time Cauchy data", NA, "not added (related only)")],
  "partly anticipated in kind; Gowdy statement new as found", "E4 adds the thick-sandwich reading and the scalar Dirichlet lineage")
C("T05", "proposition", "prop:third", PARENT + "/exact_inhomogeneous.tex", "76-86",
  "In the constant-initial-position geodesic-image class, full orbit fields at t_1..t_m determine the solution iff no mode has a common node; a third snapshot outside a countable set suffices.",
  "geodesic-image class; full orbit snapshots; qualitative uniqueness",
  [BD_DIRICHLET, VEST_DIOPH, CSSW_SNAP], "scalar criterion classical (Bessel modes here); statement for this nonlinear class new as found", "E5")
C("T06", "proposition", "prop:safe-gap", PARENT + "/snapshot_design.tex", "1-20",
  "Explicit short rational gap c=a+pi/L: sharp one-derivative loss, no finite-frequency zeros, on the geodesic-image class.",
  "full orbit snapshots at a,c; unknown U_t(a) in T_{U0}H^2; H^{s-1} vs H^{s+1}",
  [SH_RATIONAL, P("vest", "Thms 5.1, 5.3", "loaded-string strategic pairs", "constant potential", "not annotated here", "E6")],
  "partly anticipated (constant-potential Dirichlet string, Szijarto-Hegedus Thm 1); time-dependent EPD version with explicit L new as found", "E6")
C("T07", "theorem", "th:rank-two", PARENT + "/rank_two.tex", "11-22",
  "Rank-two collisions with equal induced metrics and Q_t at both times; a two-mode pair not related by any time-orientation and boundary preserving torus-equivariant isometry.",
  "obs induced metrics + Q_t; unknown P_t(a); marked torus; isometry classes",
  [P("rw", "Sec. 2, Eq. (7)", "Gowdy-to-Ernst transformation", "no observation or isometry analysis", PARENT + "/rank_two.tex l.7"), THICK],
  "no prior found", "mean-curvature argument uses det = t^{3/2} e^{-lambda/2} (CORRECTION_LEDGER row 11)")
C("T08", "proposition", "prop:ernst-fiber", PARENT + "/rank_two.tex", "130-141", "Fibre of the partial record is one-parameter; terminal metric fixes magnitude; one scalar reading fixes sign.",
  "Ernst family; O_0 vs metric", [P("rw", "Sec. 2, Eq. (7)", "transformation", "none", PARENT + "/rank_two.tex l.7")], "no prior found", "")
C("T09", "proposition", "prop:circular-loop", CI + "/circular_loop_collision.tex", "29-52",
  "Strictly subcritical circular-loop pairs with identical induced metrics, Q_t, lambda; placement expansion in epsilon.",
  "circular loops (locally Bianchi VII_0); marked record",
  [P("grubisic", "circular loop spacetimes", "the solution family", "no observation question", CI + "/circular_loop_collision.tex l.4-6"),
   P("rendall-twisted", "Sec. 3", "circular loops = Bianchi VII_0", "none", CI + "/circular_loop_collision.tex l.4-6")],
  "family attributed; collision and placement expansion new as found", "")
C("T10", "proposition", "prop:different-velocity-same-metrics", CI + "/distinct_asymptotic_velocities.tex", "41-53",
  "Polarized pairs with identical induced metrics and Q_t at two slices but different asymptotic speed profiles in (0,1); dense set of ratios.",
  "polarized; induced metrics; asymptotic speed", [BD_DIRICHLET], "no prior found", "")
C("T11", "proposition", "prop:same-speed-different-modulus", CI + "/identical_velocity_different_modulus.tex", "48-55",
  "Rank-two pairs with identical induced metrics, Q_t and asymptotic speed whose limiting metric potentials have different circle means.",
  "rank two; marked; asymptotic potential", [P("rw", "Sec. 2, Eq. (7)", "transformation", "none", PARENT + "/rank_two.tex l.7")], "no prior found", "")
C("T12", "proposition", "prop:detune", PARENT + "/detuning.tex", "1-13", "Nearby homogeneous backgrounds with exact mode cancellations T_k=0 accumulating; k^2 delta_k limit.",
  "linearized partial record", [], "no prior found", "")
C("T13", "theorem", "th:fixed-rank-two", CI + "/finite_snapshot_rank_two.tex", "113-127",
  "Under the rotation-cover condition, full orbit fields at c plus finitely many early low modes give a local bi-Lipschitz missing-P_t inverse (eq. transport-leading at l.20-29).",
  "obs P,Q at c + early low modes; unknown P_t(a); H^s / H^{s+1}",
  [CLW_STRUCT, P("dlr", "as summarized in CLW", "coupled-wave observability", "zero-order coupling, window", "CI/finite_time_observability.tex l.77", "E2")],
  "structure inherited (half-wave transport, compact-remainder estimate, kernel exclusion); discrete cover condition new as found", "E7 at l.29")
C("T14", "proposition", "prop:two-slice-open", CI + "/finite_snapshot_rank_two.tex", "209-225",
  "Open class of backgrounds (incl. rank two) with a local bi-Lipschitz inverse from one full terminal orbit snapshot and initial data.",
  "obs P,Q at c; unknown P_t(a)", [CLW_STRUCT, SH_RATIONAL], "no prior found", "")
C("T15", "theorem", "th:generic-two", CI + "/generic_two_snapshot.tex", "4-20",
  "Any smooth background with nonconstant Q(a) lies on an analytic admissible path with stable two-slice recovery outside a finite exceptional set.",
  "full orbit snapshot at a+pi/L; unknown P_t(a)", [CLW_STRUCT], "no prior found; analytic Fredholm argument standard", "")
C("T16", "theorem", "th:exact-rank-recovery", CI + "/exact_rank_two_recovery.tex", "4-18",
  "Off-node rational slice gives a local bi-Lipschitz inverse around either rank-two history, lower bound ~ |epsilon|.",
  "full orbit fields at c; unknown P_t(a); H^s / H^{s+1}", [CLW_STRUCT, SH_RATIONAL], "no prior found", "")
C("T17", "proposition", "prop:rank-two-fields", CI + "/exact_rank_two_recovery.tex", "123-133",
  "P(c) with lambda_theta(c) suffices; no finite set of later P snapshots alone gives an energy-normalized inverse.",
  "obs P and lambda_theta at c; or P at t_1..t_m", [VEST_DIOPH], "positive part new as found; negative part is the scalar Diophantine mechanism (Vest Thm 3.3) on the P channel", "E10")
C("T18", "proposition", "prop:two-metric-polarized", CI + "/metric_snapshot.tex", "59-69",
  "Near polarized backgrounds with nonconstant P(a), one short rational slice with the full induced metric gives a local bi-Lipschitz inverse.",
  "obs P,Q,lambda_theta at c; unknown P_t(a)", [SH_RATIONAL, CLW_STRUCT], "no prior found", "")
C("T19", "proposition", "prop:both-ray-holonomy", CI + "/both_velocities_holonomy.tex", "34-52",
  "Irrational gaps: no energy lower bound for both velocities from two orbit snapshots; rational gaps: bounded below iff I - H_d uniformly invertible.",
  "obs two full orbit snapshots + anchor; unknown both velocities", [CLW_STRUCT, NWX_CANCEL], "no prior found for the time-discrete holonomy test", "")
C("T20", "theorem", "th:both-circular", CI + "/both_velocities_holonomy.tex", "96-105",
  "Circular-loop backgrounds at a short rational delay: two full orbit snapshots are locally bi-Lipschitz for both velocities (radii outside a countable set).",
  "circular loops; both velocities", [P("grubisic", "circular loops", "family", "none", CI + "/circular_loop_collision.tex l.4-6")], "no prior found", "")
C("T21", "theorem", "th:both-ernst", CI + "/both_velocities_holonomy.tex", "222-232",
  "Ernst pair: two suitably placed later orbit snapshots plus the initial one recover both velocities at small amplitude.",
  "three orbit snapshots; both velocities", [CLW_STRUCT], "no prior found", "")
C("T22", "theorem", "th:full-metric-gramian", CI + "/full_metric_holonomy.tex", "45-71",
  "Terminal orbit fields plus lambda_theta bounded below up to H^{s-1} iff the transported metric Gramian sum_j B_j B_j^T >= b I; short-delay sufficient condition.",
  "obs orbit fields + lambda_theta at c (+ initial metric); unknown both velocities; H^s",
  [CLW_STRUCT, NWX_CANCEL], "Gramian form inherited from the continuous-time ray Gramian; the discrete orbit sum, metric row and two-slice statement new as found",
  "question (b): not annotated in this file before E9")
C("T23", "proposition", "prop:irrational-metric", CI + "/full_metric_holonomy.tex", "197-209",
  "Circular loops: all short positive delays (rational or irrational) give a local Lipschitz inverse for both velocities from the two induced metrics; stable in data and delay.",
  "obs two induced metrics (or orbit part + one anchor); unknown both velocities; energy norm",
  [CLW_STRUCT, THICK], "no prior found; a local, gauge-fixed, symmetric positive thick-sandwich statement", "E1 frames it")
C("T24", "proposition", "prop:low-velocity-difference", CI + "/low_velocity_tail.tex", "33-66",
  "Explicit small-data low-velocity region: map from initial data to (v,p,q,lambda_inf,Pi_inf) locally Lipschitz in Sobolev norms; limiting momentum identity.",
  "Cauchy data at tau_0; asymptotic fields; H^s",
  [P("ringstromavtd", "Thm 1", "expansions with exponential convergence under low-velocity smallness", "existence only, C^k convergence; no Lipschitz difference in H^s", CI + "/low_velocity_tail.tex l.8-10 (no locator)"),
   P("kr", "Sec. 1 (periodicity of lambda_x)", "constraint on asymptotic data in the analytic setting", "the limiting identity (eq:tail-momentum) itself not located there", NA)],
  "partly anticipated (existence); Lipschitz version new as found; locator for the asymptotic momentum identity not verified", "")
C("T25", "proposition", "prop:from-observations-to-tail", CI + "/low_velocity_tail.tex", "181-196",
  "Rank-two backgrounds in that region where finite-snapshot data determine all five asymptotic fields Lipschitz.",
  "composition", [P("ringstromavtd", "Thm 1", "asymptotic state", "no finite observation", CI + "/low_velocity_tail.tex l.8-10")], "no prior found", "")
C("T26", "theorem", "th:nonlinear-band", CI + "/nonlinear_band_recovery.tex", "58-79",
  "Frequency-assigned weighted record: (gamma - eps_T)||f|| <= ||M(U)-M(U^)|| <= (1+eps_T)||f|| on a bounded class.",
  "one coefficient per mode at assigned delays; unknown P_t(a) (or both); H^s",
  [P("aldroubi", "abstract", "space-time sampling", "linear", "CI/finite_time_observability.tex l.71-73"), P("cindea", "abstract", "time-sampled waves", "observers", "CI/finite_time_observability.tex l.71-73")],
  "no prior found; Duhamel-Gronwall argument elementary", "")
C("T27", "theorem", "th:archive-certificate", CI + "/certified_archive.tex", "18-42",
  "Interval certificate: exact centered-stencil ODE map is a contraction perturbation of the identity on a velocity ball for N=1024..4096.",
  "finite-grid archive", [P("old", "archive", "same data", "new certificate", "CI/finite_time_observability.tex l.63")],
  "internal; validated-numerics method generic (no citation)", "")
C("T28", "theorem", "th:metric-modulus", CI + "/metric_modulus.tex", "60-73",
  "Pointwise limiting metric modulus locally Lipschitz in H^2_alpha iff alpha > 3/2 (two snapshots at a rational gap, one anchor).",
  "polarized Einstein-scalar; obs P,phi at a,b + lambda(a,0); target c_lambda",
  [P("li", "Thm 1.3, Sec. 1.4", "log(T_*) intercept and sharp half-derivative gain of the linear scattering map", "linear; Cauchy data; no two-snapshot loss; no quadratic modulus", CI + "/metric_modulus.tex l.8-10", "E12")],
  "partly anticipated (linear part); nonlinear pointwise threshold new as found", "")
C("T29", "proposition", "prop:averaged-modulus", CI + "/metric_modulus.tex", "186-201",
  "Averaged modulus Lipschitz in H^2, discontinuous below; with frequency-assigned data thresholds H^1 and H^1_alpha (alpha>3/2).",
  "averaged anchor", [P("li", "Thm 1.3", "linear regularity", "no averaging question", CI + "/metric_modulus.tex l.8-10", "E12")], "no prior found", "")
C("T30", "proposition", "prop:twisted", CI + "/twisted_extension.tex", "22-34",
  "Twisted torus bundle: rank-two collision for the four-field record with speeds in (0,1); terminal metric separates the branches.",
  "type-II twisted Gowdy", [P("rendall-twisted", "Sec. 2 (unipotent monodromy)", "twisted Gowdy topology", "no observation question", CI + "/twisted_extension.tex l.19-20")],
  "topology attributed; collision new as found", "")

# ---------------------------------------------------------------- paragraph-level claims
C("P1", "paragraph", "Necessity of the cover", CI + "/finite_snapshot_rank_two.tex", "260-282",
  "If the rotation cover fails, high-carrier envelopes make the one-terminal orbit observation arbitrarily weak.", "principal order", [NWX_CANCEL, CLW_STRUCT],
  "scalar analogue of the cancellation obstruction known (NWX Thm 1.4)", "E8")
C("P2", "paragraph", "complete high-frequency test for two full metrics", CI + "/full_metric_holonomy.tex", "145-195",
  "Necessary and sufficient compact-remainder tests at irrational and rational gaps with both metric rows; eq. (rational-full-metric).", "two induced metrics",
  [CLW_STRUCT], "Gramian structure inherited; discrete statement new as found", "")
C("P3", "paragraph", "Longer placements can make both full metrics weak", CI + "/full_metric_holonomy.tex", "332-366",
  "At delays with single-ray rotation pi the two-metric criterion fails: arbitrarily weak modes with both metrics.", "circular loops, longer delays",
  [P("qinwang", "abstract", "instants must lie within pi/|Im lambda| for impulse control of coupled systems", "parabolic; finite-dimensional rotation; analogy only", NA, "not added")],
  "no prior found", "")
C("P4", "paragraph", "Why the number of delayed slots grows", CI + "/nonlinear_band_recovery.tex", "174-198",
  "With one reading per mode, order log K distinct times is necessary for uniform energy conditioning.", "constant background, linear",
  [VEST_DIOPH], "same Diophantine mechanism as Vest Thms 3.3/4.1; statement for assigned slots new as found", "E11")
C("P5", "paragraph", "local two-time compatibility equation", CI + "/both_velocities_holonomy.tex", "181-218",
  "Derivative onto both terminal orbit fields; two-slice boundary-value problem locally solvable; one compatibility equation from the momentum constraint.",
  "circular loops", [], "no prior found", "")
C("P6", "paragraph", "archive tangent measurement", PARENT + "/archive_application.tex", "1-51",
  "Measured tangent defect 0.062 on the archived grids.", "numerical", [P("old", "archive", "same data", "new measurement", NA)], "internal", "")
C("P7", "paragraph", "exact expression for the circle mean", CI + "/metric_modulus.tex", "303-339",
  "Quadrature-free identity for the mean limiting potential in the polarized case.", "polarized",
  [], "unresolved: not searched specifically; plausibly a classical energy-virial identity", "smallest test: search Gowdy energy/virial identities (e.g. Grubisic-Moncrief, Chrusciel-Isenberg-Moncrief)")


def shorten(x):
    return x.replace(CI, "CI").replace(PARENT, "PARENT")


SUMMARY = """## Summary of the audit

* No source found subsumes a theorem or proposition of the November master. Several results are partly anticipated in scalar or linear form, and the null-transport criteria inherit their form from the coupled-wave ray Gramian of Cui, Laurent and Wang.
* The largest attribution gap is in mathematical relativity: two induced metrics on two slices is Wheeler's thick-sandwich question (stated in Bartnik-Fodor 1993), and a vacuum counterexample to thick-sandwich uniqueness is already known in spherical symmetry (O Murchadha-Roszkowski 2006, Sec. VI). Neither the master nor any input mentions it.
* The scalar two-time sources are cited (Vest, Christensen et al.) without the original theorem: Bourgin-Duffin 1939 Thm 1 (two photographs of a string) and Szijarto-Hegedus 2012 Thm 1 (rational gap, one-derivative loss with a potential).
* (a) The survey is G. Wang, Geometric Characteristics of Observable Regions, Proc. ICM 2026 Vol. 7, SIAM, pp. 249-266, doi:10.1137/25M1800809. Its two-time-point line traces to Wang-Wang-Zhang, JEMS 21 (2019), Thm 1.1 (arXiv:1606.05861). The survey's reference list contains no two-instant wave result and not CLW. It belongs in the introduction at CI/finite_time_observability.tex l.67-68 (edit E1).
* (b) The introduction's citation of Cui, Laurent and Wang (l.75-78) does not say what is inherited, gives no theorem, and neither the transport formula (CI/finite_snapshot_rank_two.tex l.20-29) nor the metric theorem (CI/full_metric_holonomy.tex l.45-71) cites it. Edits E2, E7 and E9 state the inherited part (half-wave transport, Thms 1.4 and 2.1; ray-Gramian criterion, Thms 1.1 and 1.3; kernel exclusion, Thm 1.2) and the part that is not covered (two-slice observation, finite ray-hop sum, metric channel, rational and irrational criteria, explicit kernel removal).
"""

E1_COMPARISON = """
## Comparison with the August E1 manuscript and its citation matrix

The August E1 manuscript (repo root `PAPER_E1_*`, `CQG_*`) claimed a boundary-state sufficiency test for a finite-window reconstruction. `CI/CORRECTION_LEDGER.md` records how the November master changes that claim: the stored tuple is algebraically equivalent to the record O_0 (row 2), the 0.82215 secant score is decoder evidence on one mask (row 3), exact counterexamples now exist only at resonant placements (row 2), the determinant sign is corrected (row 11), and every conclusion is tied to its own data and norms (row 12). Against the historical matrix (`reviews/2026-11-25_novelty_validity_strategy/CITATION_MATRIX.md`):

| Historical item | Status in the November master |
|---|---|
| Amorim-Bernardi-LeFloch, the closest omitted E1 antecedent | now cited at CI/finite_time_observability.tex l.69 and l.92 |
| Lim (2008) publisher title and printed-formula version | publisher title adopted in the bibliography; Eq. (22) locator verified on arXiv v2 |
| Lim-Andersson-Garfinkle-Pretorius (2009) true-spike formula (A4) | not cited; the November text no longer uses the true-spike formula |
| Chrusciel-Isenberg-Moncrief; Beyer-LeFloch Sec. 3.4 (free metric constant) | not cited; the November text treats the additive anchor as the elementary quadrature constant (optional citation, not patched) |
| Ringstroem expansions; Li (2408.12427) | cited at CI/low_velocity_tail.tex l.10 without theorem locators |
| Kichenassamy-Rendall, Rendall, Beyer-LeFloch, Ames-Beyer-Isenberg (singular data) | not cited; the November text makes no singular-initial-value claim |
| Torre; Niedermaier-Sedighi Jafari (Dirac observables) | not cited; they concern constants of motion, not slice data, and no November claim depends on them |
| E1 reference-list defects ([3], [5]-[6], [16]) | the affected entries are absent from the November bibliography |
"""


def main():
    out = sys.argv[1]
    for c in claims:
        c["file"] = shorten(c["file"])
        for p in c["priors"]:
            p["annotated_before"] = shorten(p["annotated_before"])
    used = sorted({p["source"] for c in claims for p in c["priors"]})
    data = dict(date=DATE, repo_head=REPO_HEAD, paths=dict(PARENT=PARENT, CI=CI),
                n_claims=len(claims), sources=S, sources_cited_in_table=used, claims=claims)
    with open(os.path.join(out, "claim_source_table.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    L = []
    w = L.append
    w(f"# Claim-to-source table, {DATE}\n")
    w(f"Clone HEAD `{REPO_HEAD}`, unmodified. Line numbers are before the proposed patch; the last column of each prior names the edit in `CHANGE_REQUESTS.md` that adds or sharpens the annotation. "
      f"`PARENT` = `{PARENT}`, `CI` = `{CI}`. Statements about sources are paraphrases.\n")
    w(f"Claims audited: {len(claims)} (abstract {sum(c['kind']=='abstract' for c in claims)}, introduction {sum(c['kind'].startswith('intro') for c in claims)}, "
      f"theorem and proposition statements {sum(c['kind'] in ('theorem','proposition') for c in claims)}, paragraph-level claims {sum(c['kind']=='paragraph' for c in claims)}). "
      f"Sources examined: {len(S)} (see the list at the end).\n")
    w("Verdict vocabulary: *attributed* (prior exists and is cited where used); *partly anticipated* (a prior result covers a special case or the mechanism); "
      "*structure inherited* (the form of the criterion or argument comes from a prior result); *no prior found* (as of the search date, within the coverage in `SEARCH_LOG.md`); *internal* (E1 lineage).\n")
    w(SUMMARY)
    for c in claims:
        lab = f" `{c['label']}`" if c["label"] else ""
        w(f"\n## {c['id']} ({c['kind']}){lab}\n")
        w(f"`{c['file']}` lines {c['lines']}. {c['claim']}\n")
        w(f"Setting (observation; unknown; data; norm): {c['setting']}\n")
        w(f"**Verdict:** {c['verdict']}." + (f" {c['notes']}" if c["notes"] else "") + "\n")
        if c["priors"]:
            w("| Prior | Identifier | Theorem or page | Overlap | Difference | Annotated in clone | After patch |")
            w("|---|---|---|---|---|---|---|")
            for p in c["priors"]:
                w(f"| {p['source']} | {p['identifier']} | {p['locator']} | {p['overlap']} | {p['difference']} | "
                  f"{p['annotated_before']} | {p['annotated_after']} |")
    w(E1_COMPARISON)
    w("\n## Sources examined\n")
    w("| Key | Reference | Identifier | Access in this audit | In the November master |")
    w("|---|---|---|---|---|")
    for k, s in S.items():
        w(f"| {k} | {s['cite']} | {s['id']} | {s['access']} | {s['in_master']} |")
    with open(os.path.join(out, "CLAIM_SOURCE_TABLE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"claims={len(claims)} sources={len(S)} sources_cited_in_table={len(used)}")


if __name__ == "__main__":
    main()
