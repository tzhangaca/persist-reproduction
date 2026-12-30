# Incremental verification — 2026-12-28

The 1.0.0 file manifest was verified before integration (225 files, no discrepancy). Of those 225 files, 221 remain byte-identical and four documentation/metadata files (README, NOTICE, CITATION.cff, EXTENSIONS) were updated. All original frozen source, primary expected results, original replay scripts and historical verification remain unchanged. The original checksum list is retained in provenance/v1.0.0_SHA256SUMS.txt as a historical reference, not as the current distribution manifest.

## Exploratory environment and checks
Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, threadpoolctl 3.6.0 (Linux x86-64). In the existing environment, repro/check_exploratory.py passed:
- 108 exact conditional allocations and 3,375 histogram fixture allocations;
- CLI validation and artificial data example;
- 2 selected/summary table CSVs, 2 matched-model comparison CSVs and 3 simulated-policy summary CSVs, regenerated from preserved aggregates;
- 36 score-tail rows matched the frozen expected/results.json;
- included aggregate file hashes remained unchanged.

See provenance/exploratory_verification_1.1.0.log for the test output. The top-level integrity manifest includes all distributed files. The primary replay still requires its original pinned Python 3.10.19 environment. Original data, score checkpoints and external simulator workspaces are not in this package. This incremental review did not rerun training, regenerate all synthetic worlds, verify fresh dependency installation or independently reproduce the full event-level pipeline. The explicit-input FDH adapter was checked at its CLI entry point and uses the tested historical calculations; it has not completed a real-input replay here. No new empirical claim follows from these checks.

## Amount-partition sensitivity increment — 2026-12-29

All twelve original FDH score artifacts and the original FDH data file matched their historical SHA-256 values. The exploratory FDH replay completed without training new models. The archived 48 metrics, 96 reference, 360 lag, 6 span and 12 account-precision rows agreed with the new outputs (numeric rtol/atol 1e-9). A post-hoc 240-row amount-partition grid was computed from the same scores. Five-bin exact expectations agree with the historical expectations where available (U2 max absolute difference 1.64e-11; pairs 8.53e-14). The new exact profile kernel was checked against 288 enumerated allocation configurations. This does not replace the frozen primary experiment. The statement in the previous section describes the 2026-12-28 review only.

## Release verification — 2026-12-29

The 1.1.0 release differs from the preceding candidate only in four documentation files (README, CHANGELOG, this file and the exploratory extension README: manuscript references and root-relative command paths), this section and the added log `provenance/release_verification_1.1.0.log`. No code, configuration, frozen source or result file changed. After regenerating SHA256SUMS.txt (288 files at the time of the checks), we ran:

- in the pinned primary environment (Python 3.10.19, NumPy 2.2.5, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, LightGBM 4.6.0; macOS arm64): `repro/check_package.py` (PASS), `repro/smoke_test.sh` (identity verified, known-answer pass, 28 synthetic model fits, bitwise self-comparison), `repro/run_frozen_tests.sh` (90 passed, 3 deselected as documented) and the simulation-validation tests (28 passed);
- in the exploratory environment from `extensions/exploratory_audit/requirements.txt` (Python 3.12.13) and, for information only, with pandas 3.1.2 (Python 3.13.11): `repro/check_exploratory.py`, `repro/verify_rq2_exact.py` and `extensions/exploratory_audit/code/verify_v26_replay.py`, all passing.

The original FDH data and score checkpoints are not distributed, so this verification does not repeat the event-level replay or regenerate the amount-partition grid; it checks the retained outputs.

## Numerical cross-check of the amount-partition grid — 2026-12-29

The grid in `extensions/exploratory_audit/results/amount_partition_sensitivity.csv` was computed with `code/profile_exact.py`, which evaluates log-binomial coefficients as differences of log-gamma values. In very large strata this loses absolute accuracy (of order machine epsilon × M log M) in small expectations. fp-persistence-audit 0.2.0 evaluates the same expectations with log1p products. We reran `amount_sensitivity.py` unchanged, from the original FDH data and the twelve original score checkpoints (all hashes as in `INPUT_MANIFEST.csv`), once with the frozen kernel and once with the 0.2.0 kernel substituted at import. All 240 rows and all integer columns agree. The largest differences from the archived CSV with the 0.2.0 kernel are 3.9e-9 in expected U2 (2.5e-10 relative), 6.3e-10 percentage points in excess U2, and below 1e-13 in expected pairs, pair ratios and movable fractions. All 42 values derived from the grid that the manuscript reports are identical at their published precision. A rerun of the frozen kernel on macOS arm64 differs from the archived Linux x86-64 values by up to 5.2e-10 in expected U2, a platform difference of the same origin. The archived CSV and the frozen code are unchanged. Output: `provenance/v26_grid_numerical_crosscheck.log`.
