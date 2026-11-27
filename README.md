# Gowdy observability: public source and evidence pipeline

Selected source code and saved numerical evidence for the Gowdy two-metric-snapshot investigation, plus historical boundary-state reproduction controls.

## Scope

This repository is a reproducibility archive, not a manuscript or a new scientific certification. It retains favorable and adverse numerical records. Some historical geometric interpretations were corrected in subsequent research; a stored pass is not a blanket physical-validity claim.

The current mathematical investigation concerns local recovery from two full marked metric slices under fixed-orbit, anchor, delay and regularity assumptions. These files alone do not constitute the complete theorem or proof. Manuscripts, proof drafts, review reports, correspondence and agent notes remain in a separate private repository.

## Layout

- `research/`: selected computational source and machine-readable evidence from dated investigations. The export manifest records the exact version of each file.
- `reproduction/inputs/`: selected frozen historical sources and data.
- `verification/` and `reconstruction-adjudication/`: historical numerical controls and their saved outputs.
- `EXPORT_MANIFEST.json`: exact exported file identities and byte sizes.
- `tools/verify_export.py`: read-only integrity and Python syntax checks.

## Verify the checkout on Linux

```sh
python3 tools/verify_export.py
```

This uses only the Python standard library and does not require the private parent. It verifies all exported bytes and parses Python sources without running the scientific programs. It does not regenerate certificates or establish mathematical correctness.

## Single-harmonic recovery at two fixed amplitudes

From a clean Linux checkout, [replay the single-harmonic certificate](research/2026-11-26_two_metric_slice_v3/s_halfturn_fixed_eps/REPLAY_COROLLARY.md). The replay starts with the two stored matrix enclosures, checks their positive lower bounds, and propagates them through band elimination to the stated recovery radii and five-field multipliers. The derivative-variation and tail bounds enter as saved inputs.

## Scientific execution

Run scientific calculations on Linux, from a disposable working copy. Producers may overwrite output files beside their source. Do not run shell launchers indiscriminately: they retain historical CPU assignments and host-specific environment paths.

The historical input requirements are in `reproduction/requirements.txt`; they are not an environment lock for every November route. Those routes may need additional packages or their recorded Linux environment.

Several archived scripts contain absolute paths to the original shared checkout and external Linux scratch. Review `DEPENDENCIES.json` before selecting a replay. External arrays, excluded private review materials and operator environments have not been silently bundled. This archive is not yet a portable end-to-end replay of every recent result. The integrity check above is self-contained.

## Repository boundaries

This public repository has fresh history and is pinned as `pipeline/` by the private project. Private manuscript/review history was not imported. The older `RonBibb/line-e-boundary-state-paper` repository is a separate historical publication and has not been changed by this split.
