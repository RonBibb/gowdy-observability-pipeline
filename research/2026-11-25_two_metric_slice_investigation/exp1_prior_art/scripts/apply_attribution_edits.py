#!/usr/bin/env python3
"""Apply the proposed attribution edits to a SCRATCH COPY of the clone.

Usage: python3 -I apply_attribution_edits.py <scratch-copy-root>

Each edit is an exact replacement that must match exactly once. The
script refuses to run on the investigation clone itself. Its only purpose
is to generate attribution.patch with `git diff`; the clone is never edited.
"""
import os
import sys

CLONE = "/mnt/linux-research/research-runs/2026-11-25_gowdy_two_metric_slices/repo"
PARENT = ("research/2026-11-25_snapshot_observability/extensions/"
          "2026-11-25_nonlinear_snapshot_obstructions")
CI = PARENT + "/continued_investigation"

EDITS = []


def edit(rel, old, new, tag):
    EDITS.append((rel, old, new, tag))


# E1: introduction, thick-sandwich framing, scalar two-time sources, Wang survey.
edit(CI + "/finite_time_observability.tex",
     r"""Two-time observation and small-denominator results for scalar waves
give an important comparison \cite{vest,cssw}. Gowdy forward and
""",
     r"""Wheeler's thick-sandwich conjecture, in the form stated in
\cite{bartnikfodor}, asks for a unique vacuum spacetime in which two
given three-metrics are induced on disjoint Cauchy surfaces.
Spherical symmetry already gives counterexamples: two spherical
three-geometries embed together in every Schwarzschild solution of
sufficiently large mass \cite[Section~VI]{omurchadha}. Here both slices
are level sets of the areal time and the torus marking is fixed, so
the question becomes a two-time problem for a wave map.
For the vibrating string, data at two times form a Dirichlet problem
whose solution is unique exactly when the time gap is not a rational
multiple of the travel time along the string
\cite[Theorem~1]{bourginduffin}.
Two-time observability and small-denominator results for scalar waves
give an important comparison \cite{szijarto,vest,cssw}. In control
theory, an observability inequality at two time points was proved for
the free Schr\"odinger equation \cite[Theorem~1.1]{wwz}, and the
geometry of observable regions for this and related inequalities is
surveyed in \cite{wangicm}. Gowdy forward and
""", "E1")

# E2: introduction, what the null-transport argument inherits from coupled-wave control.
edit(CI + "/finite_time_observability.tex",
     r"""only in its initial velocity. The null-transport argument
is related to geometric-optics observability for coupled
waves \cite{dlr,clw}, here with discrete orbital snapshots
rather than observation through a spatial control window.
""",
     r"""only in its initial velocity.
The null-transport argument adapts a structure known for coupled
waves. For waves coupled by first-order terms on a compact manifold
without boundary and observed through a control window, an
observability estimate up to a compact remainder holds exactly when an
ordinary differential equation for the polarization along each ray is
controllable, and its Gramian gives the optimal high-frequency
constant \cite[Theorems~1.1 and 1.3]{clw}. For time-independent
coefficients the full estimate is equivalent to this condition
together with unique continuation of eigenfunctions
\cite[Theorem~1.2]{clw}; see also \cite{dlr}.
In the Gowdy linearization the first-order coupling is the pulled-back
connection of the target, and the polarization is parallel transported
along the two null rays. Those results concern a control window.
Here two slices replace the window, so each ray is seen only at its
ends, and the Gramian becomes a finite sum along the orbit of the
shift that joins the two null families. The metric reading
supplied by the momentum constraint, the rational and irrational
criteria and the removal of the finite-dimensional kernel are not
covered by them. For the free scalar wave on the circle observed on a
measurable space-time set, observability also requires that the two
characteristic components cannot cancel on that set
\cite[Theorem~1.4]{nwx}. Global controllability of wave maps from the
circle into compact Riemannian targets is characterized by the
homotopy class of the data in \cite{ckx}.
""", "E2")

# E3: bibliography, new entries and an arXiv locator for clw.
edit(CI + "/finite_time_observability.tex",
     r"""\bibitem{berger} B. K. Berger and V. Moncrief,
""",
     r"""\bibitem{bartnikfodor} R. Bartnik and G. Fodor,
On the restricted validity of the thin sandwich conjecture,
\emph{Phys. Rev. D} 48 (1993), 3596--3599.
\href{https://arxiv.org/abs/gr-qc/9304004}{arXiv:gr-qc/9304004}.

\bibitem{berger} B. K. Berger and V. Moncrief,
""", "E3a")
edit(CI + "/finite_time_observability.tex",
     r"""\S\S III--IV, especially Eq.~(3.19).
""",
     r"""\S\S III--IV, especially Eq.~(3.19).

\bibitem{bourginduffin} D. G. Bourgin and R. Duffin,
The Dirichlet problem for the vibrating string equation,
\emph{Bull. Amer. Math. Soc.} 45 (1939), 851--858.
\href{https://doi.org/10.1090/S0002-9904-1939-07103-6}{DOI}.
""", "E3b")
edit(CI + "/finite_time_observability.tex",
     r"""\emph{ESAIM Control Optim. Calc. Var.} 26 (2020), 14.
\href{https://doi.org/10.1051/cocv/2020004}{DOI}.
""",
     r"""\emph{ESAIM Control Optim. Calc. Var.} 26 (2020), 14.
\href{https://doi.org/10.1051/cocv/2020004}{DOI}; theorem numbers
as in \href{https://arxiv.org/abs/1810.00512}{arXiv:1810.00512v3}.
""", "E3c")
edit(CI + "/finite_time_observability.tex",
     r"""\href{https://doi.org/10.1051/cocv/2014042}{DOI}.
""",
     r"""\href{https://doi.org/10.1051/cocv/2014042}{DOI}.

\bibitem{ckx} J.-M. Coron, J. Krieger and S. Xiang,
Wave maps from circle to Riemannian manifold: global controllability
is equivalent to homotopy.
\href{https://arxiv.org/abs/2509.12779}{arXiv:2509.12779}.
""", "E3d")
edit(CI + "/finite_time_observability.tex",
     r"""\href{https://arxiv.org/abs/0710.0628}{arXiv:0710.0628}, Eq.~(22).
""",
     r"""\href{https://arxiv.org/abs/0710.0628}{arXiv:0710.0628}, Eq.~(22).

\bibitem{nwx} J. Niu, M. Wang and S. Xiang,
Symmetry conditions for spacetime observability of wave equations
on the torus.
\href{https://arxiv.org/abs/2512.09873}{arXiv:2512.09873}.

\bibitem{omurchadha} N. \'O Murchadha and K. Roszkowski,
Embedding spherical spacelike slices in a Schwarzschild solution,
\emph{Class. Quantum Grav.} 23 (2006), 539--547.
\href{https://arxiv.org/abs/gr-qc/0307050}{arXiv:gr-qc/0307050}.
""", "E3e")
edit(CI + "/finite_time_observability.tex",
     r"""\href{https://arxiv.org/abs/gr-qc/0103102}{arXiv:gr-qc/0103102}.
""",
     r"""\href{https://arxiv.org/abs/gr-qc/0103102}{arXiv:gr-qc/0103102}.

\bibitem{szijarto} A. Szij\'art\'o and J. Heged\H{u}s,
Observation problems posed for the Klein--Gordon equation,
\emph{Electron. J. Qual. Theory Differ. Equ.} 2012, no.~7, 1--13.
\href{https://doi.org/10.14232/ejqtde.2012.1.7}{DOI}.
""", "E3f")
edit(CI + "/finite_time_observability.tex",
     r"""\href{https://arxiv.org/abs/1305.6461}{arXiv:1305.6461}.
\end{thebibliography}
""",
     r"""\href{https://arxiv.org/abs/1305.6461}{arXiv:1305.6461}.

\bibitem{wangicm} G. Wang, Geometric characteristics of observable
regions, in \emph{Proceedings of the International Congress of
Mathematicians 2026}, Vol.~7, SIAM (2026), 249--266.
\href{https://doi.org/10.1137/25M1800809}{DOI}.

\bibitem{wwz} G. Wang, M. Wang and Y. Zhang,
Observability and unique continuation inequalities for the
Schr\"odinger equation, \emph{J. Eur. Math. Soc.} 21 (2019),
3513--3572. \href{https://arxiv.org/abs/1606.05861}{arXiv:1606.05861}.
\end{thebibliography}
""", "E3g")

# E4: exact collisions as a thick-sandwich nonuniqueness and a lifted scalar Dirichlet kernel.
edit(PARENT + "/exact_inhomogeneous.tex",
     r"""Any finite collection of snapshots selected from the nodes
""",
     r"""In the language of the thick-sandwich problem \cite{bartnikfodor},
these are distinct vacuum developments between the same two marked
areal slices. In the spherical examples of \cite{omurchadha} the two
geometries embed together in Schwarzschild solutions of every
sufficiently large mass; here the areal time, both slices and the
marking are fixed. The pair lifts, through the geodesic image, a
nonuniqueness of the two-time Dirichlet problem for the scalar
equation of $w$, the analogue of the string case
\cite[Theorem~1]{bourginduffin} with the Bessel combinations
\eqref{eq:invisible} in place of sines.

Any finite collection of snapshots selected from the nodes
""", "E4")

# E5: finitely many scalar snapshots after the third-snapshot proposition.
edit(PARENT + "/exact_inhomogeneous.tex",
     r"""exceptional set.
\end{proof}

\input{snapshot_design.tex}
""",
     r"""exceptional set.
\end{proof}

Finitely many snapshots of the free string are treated quantitatively
in \cite[Section~4]{vest}, and three snapshots of the free wave
equation on $\mathbb R^n$ in \cite[Section~3]{cssw}.

\input{snapshot_design.tex}
""", "E5")

# E6: the constant-potential antecedent of the safe-gap estimate.
edit(PARENT + "/snapshot_design.tex",
     r"""sharpness for the pair $a,c$.
\end{proof}
""",
     r"""sharpness for the pair $a,c$.
\end{proof}

For a string with a constant potential, two snapshots at a rational
gap with no vanishing modal transfer determine the Cauchy data with a
loss of one derivative \cite[Theorem~1]{szijarto}, see also
\cite[Theorem~5.1]{vest}. Here the potential $1/(4t^2)$ comes from the
Gowdy damping and depends on time, the circle carries a zero mode, and
the placement $c=a+\pi/L$ excludes finite-frequency zeros explicitly.
""", "E6")

# E7: the transport formula is the one-dimensional half-wave reduction.
edit(CI + "/finite_snapshot_rank_two.tex",
     r"""For integer $s\ge1$, $R_t$ maps $H^{s-1}$ boundedly to
$H^{s+1}$ on any smooth regular-time interval in question.
""",
     r"""For integer $s\ge1$, $R_t$ maps $H^{s-1}$ boundedly to
$H^{s+1}$ on any smooth regular-time interval in question.
This is the one-dimensional form of the half-wave reduction for waves
coupled by first-order terms \cite[Theorems~1.4 and 2.1]{clw}: the
principal part is scalar, so at leading order the coupling only
transports the polarization along the two families of rays, and the
remainder is one order smoother.
""", "E7")

# E8: the scalar analogue of the necessity construction.
edit(CI + "/finite_snapshot_rank_two.tex",
     r"""lower bound. This argument concerns the full orbit
snapshot without an additional terminal $\lambda$ reading.
""",
     r"""lower bound. This argument concerns the full orbit
snapshot without an additional terminal $\lambda$ reading.
For the free scalar wave on the circle observed on a measurable
space-time set, the analogous obstruction beyond ray coverage is the
cancellation of the two characteristic components on that set
\cite[Theorem~1.4]{nwx}.
""", "E8")

# E9: what the metric theorem inherits, at its point of use.
edit(CI + "/full_metric_holonomy.tex",
     r"""horocycle arc in the upper half-plane.
\end{theorem}
""",
     r"""horocycle arc in the upper half-plane.
\end{theorem}

Condition \eqref{eq:metric-gramian} plays the role of the ray Gramian
of \cite[Theorems~1.1 and 1.3]{clw}. There the observed polarization
is integrated in time along a ray; here the two slices see each ray
only at its ends, and the integral becomes the finite sum of metric
readings along the orbit of $\mathcal U_d$. The proof below is
self-contained. As in \cite[Theorem~1.2]{clw}, a full inverse follows
from the estimate with a compact remainder once a finite-dimensional
kernel is excluded.
""", "E9")

# E10: the P-only negative statement and its scalar antecedent.
edit(CI + "/exact_rank_two_recovery.tex",
     r"""derivative at the reference background, a
contradiction.
\end{proof}
""",
     r"""derivative at the reference background, a
contradiction.
\end{proof}

For two snapshots of the free string the same Diophantine mechanism
forces a loss of at least one derivative \cite[Theorem~3.3]{vest}.
""", "E10")

# E11: the slot-count lower bound and its scalar antecedent.
edit(CI + "/nonlinear_band_recovery.tex",
     r"""argument applies if the maximum of all available
readings per mode is used.
""",
     r"""argument applies if the maximum of all available
readings per mode is used.
The same approximation step limits snapshots of the free string:
two instants cost at least one derivative, and further instants
reduce the loss \cite[Theorems~3.3 and 4.1]{vest}.
""", "E11")

# E12: what the Kasner scattering theorem already gives at the metric modulus.
edit(CI + "/metric_modulus.tex",
     r"""correction \cite[Theorem~1.3 and Section~1.4]{li}.
The result below concerns its contribution to the nonlinear
pointwise metric modulus after inversion of two field
snapshots.
""",
     r"""correction \cite[Theorem~1.3 and Section~1.4]{li}.
That theorem also gives the sharp regularity of the linear map from
Cauchy data to asymptotic data, a gain of half a derivative in a
space modified by the same logarithm. The result below concerns its
contribution to the nonlinear pointwise metric modulus after
inversion of two field snapshots.
""", "E12")


def main():
    root = os.path.realpath(sys.argv[1])
    if root == os.path.realpath(CLONE):
        raise SystemExit("refusing to edit the investigation clone")
    for rel, old, new, tag in EDITS:
        path = os.path.join(root, rel)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{tag}: expected one match in {rel}, found {n}")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text.replace(old, new))
        print(f"{tag}: applied to {rel}")


if __name__ == "__main__":
    main()
