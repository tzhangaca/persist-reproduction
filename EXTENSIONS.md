# Supplementary workflows

Commands are run from the package directory. Use new output directories for generated results. The table distinguishes entry points from full standalone reproductions: some historical workflows require additional inputs or the original research checkout. For the exploratory analyses that can be checked without external data, start with the [root quick start](README.md#quick-start-check-the-included-results).

| Analysis | Entry points and requirements |
|---|---|
| A, E, N0 | `simulation_validation/src/stage_a.py`, `stage_e.py`, `stage_n0.py`; run `PYTHONPATH=frozen_repo/src:. python -B -m pytest -q simulation_validation/tests`. |
| N, H, C | `simulation_validation/src/` and `config/`. Historical Git and prior-artifact checks still apply. Stage C includes the two required H aggregate inputs and their manifest. |
| CardSim | `extensions/cardsim/README.md`. Requires the pinned upstream checkout, calibration inputs and a Parquet engine. |
| BankSim | `extensions/banksim/scripts/`. Obtain the original CSV. Run `PYTHONPATH=frozen_repo/src:extensions/banksim python -B extensions/banksim/scripts/run_banksim_preflight.py --csv INPUT --output PREFLIGHT.json`. The full runner takes `--csv`, `--plan extensions/banksim/EXTERNAL_VALIDATION_ANALYSIS_PLAN.md` and `--output-dir NEW_DIR`. |
| Mendeley | `extensions/mendeley/canonical_runner.py` and `diagnostic_helper.py`; requires the original input and specified research source. See `--help`. |
| Seed extension | `extensions/seed_sensitivity/` and the Figure E 60-run aggregate CSV. The historical runner requires the original research checkout, validated worker and reconstructed artifacts. |
| RQ2 sensitivities | `repro/verify_rq2_exact.py` checks the included exact-reference CSV. `repro/verify_entity_bootstrap.py` also requires the separately saved arrays and historical result JSON. |
| Coverage recount | `extensions/coverage_recount/README.md`; requires original dataset files. |

A/E/N0 and the adapter tests were exercised during the release review. The full extension runs listed above have not all been repeated from this distribution. The dated analysis plans retain their original chronology.

## Data and generator sources

- [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook)
- [CardSim](https://github.com/jeffallen13/cardsim), commit `eb8b73cf78a6f3267c219417a79b9d1e4d8c9c5e`
- [BankSim](https://www.kaggle.com/datasets/ealaxi/banksim1)
- [Mendeley dataset, version 2](https://doi.org/10.17632/ktbthg777x.2)

Obtain the upstream files from their respective sources. No upstream generator code or raw datasets are bundled.


## V1.1.0 exploratory audit

See extensions/exploratory_audit/README.md for account baselines, concentration, lag diagnostics, archived simulation summaries and the explicit-input FDH replay. This addition does not modify the preregistered workflow.
