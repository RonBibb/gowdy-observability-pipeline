# Single-harmonic recovery at two fixed amplitudes

This replay checks Corollary 7.2 from two archived matrix enclosures. It runs on Linux with Python, NumPy and mpmath. The recorded run used Python 3.10.12, NumPy 2.2.6 and mpmath 1.3.0 on aarch64, with one BLAS thread.

From the repository root, choose a new output directory and run

```sh
python3 -B research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps/replay_corollary.py \
    --output-dir /tmp/gowdy-corollary-replay
```

The command takes about a minute on the reference machine. It writes `summary.json` and the per-amplitude inputs passed between stages, results and logs. A zero exit status requires the printed bounds to hold at both amplitudes. Compare the output with the [recorded summary](evidence/replay_corollary/summary.json). Floating-point eigensolvers can return different candidate decompositions. The certified inequalities are the comparison of interest.

| Amplitude | Augmentation coefficient | Required derivative floor divided by ε² | Guaranteed radius | Maximum five-field multiplier |
|---|---:|---:|---:|---:|
| 0.0003 | 20 | 1.7471 | 6.920649e-11 | 5.313277e8 |
| 0.0001 | 8 | 2.168 | 9.671931e-12 | 3.817077e9 |

## What the replay checks

1. For each stored order-three matrix, `s_eigcert3.py` bounds the eigenvector orthogonality defect, residual and enclosure error. It uses the actual real and imaginary components to enclose their norms and accounts for rounding the saved midpoints and radii.
2. The driver pairs each fresh positive decision with the auxiliary positivity premise from the same amplitude. `s_elim3.py` includes the low/high coupling and remainder bounds to obtain a floor for the full observation derivative. The cutoffs are `K1=64` and `K_r=16`. The threshold coefficient is the actual binary64 value stored as `2.4` throughout both stages.
3. The driver composes the resulting floor with the archived derivative-variation and singular-tail estimates. It compares the radius and multipliers with the stated decimals using rational arithmetic. The tail constants come from the matching `v2_quarter_turn_byproduct` rows of `tc_tail_constant/out/tc_constants.json`.

Matrix assembly, the auxiliary positivity calculation, the coupling and remainder estimates, and the nonlinear and tail estimates enter as archived inputs. The summary identifies inputs and scripts by SHA-256. The packaged numerical helper `ref_homog_cell.py` supplies the interval context used by `s_hiband.py` during elimination.

The optional `--mu-large` and `--mu-small` arguments change the augmentations. The manuscript uses the defaults above. A failed positivity test stops the replay. A weaker positive floor is propagated to the reported bounds and can cause the decimal comparisons to fail.
