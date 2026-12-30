# Exploratory audit extension (PERSIST 1.1.0)

This extension accompanies the manuscript. It contains the exploratory calculations and aggregate results reported in the paper, separate from the preregistered primary study. It contains no raw payment records, fitted model binaries, per-event scores or customer identifiers.

## Run without original research data

Use the separate Python 3.12 environment described in the [root quick start](../../README.md#quick-start-check-the-included-results). The tested version is Python 3.12.16. From the package root:

    python -B repro/check_exploratory.py

The standalone check enumerates 108 conditional allocations and the 3,375-allocation histogram fixture, tests the paired flag-only/score CLI, recomputes selected FDH tables, paired comparisons, historical simulated-policy summaries and confirms 36 archived score-tail rows against the original expected JSON. Temporary outputs are compared against retained CSVs. Neither the frozen primary study nor the exploratory event-level pipeline is rerun by this command.

### Run the included artificial audit example

For a general-purpose audit of your own data, use [fp-persistence-audit 0.2.0](https://pypi.org/project/fp-persistence-audit/0.2.0/). The example below demonstrates the historical research CLI, which uses its own input schema and scope.

    python -B extensions/exploratory_audit/code/offline_report.py extensions/exploratory_audit/code/example_events.csv ../persist_demo --flag flags_A --flag flags_B

Columns: event_id (unique), entity_id (caller-defined link), timestamp (ISO 8601, interpreted in UTC), fraud_label (0/1), amount (nonnegative), context (caller-defined category), and one or more binary flag columns. Optional --score arguments follow the flag order. The input uses labeled, aligned events; an artificial example is included. The three output CSVs provide aggregate count and account metrics, date-nested conditional recurrence by exposure cohort, and lag-pair ratios through 30 days. The cohort CLI uses the context-only recurrence reference; the fuller within-exposure pair expectation is in the study replay and its archived results. It does not train a model, resolve customer identity, deduplicate retries, infer customer harm, or implement a production fraud threshold. Blank ratios denote undefined values; sparse results should stay local. The audit window is limited to 91 calendar dates by the CLI. The historical histogram helper has implementation limits (fewer than 100 opportunities per occupied entity-context cell and fewer than 1,000,000 events per context); these are not theoretical conditions.

## Reproduce exploratory FDH results from event-level inputs

Follow the root README for the original pinned FDH generator and primary training workflow. Keep the generated original FDH CSV and the twelve original or regenerated FDH score checkpoints (LogisticRegression, RandomForest, LGBM-Base, each at seeds 101, 202, 303, 20260916). The new entry point uses explicit paths rather than a private working-directory convention:

    python -B extensions/exploratory_audit/code/replay_fdh.py --data ../fdh/fdh_confirmation.csv --scores ../fdh_replay/run/checkpoints/scores --output ../exploratory_fdh_replay

The generator CSV must match the hash in INPUT_MANIFEST.csv. The program requires the original checkpoint hashes by default. If scores were regenerated using the original training workflow and have different artifact bytes, pass --allow-regenerated-scores explicitly; its receipt records which hashes differ. This is a new fit check, not an identical historical input replay. The historical code computes the same operating points and metrics, without changing the paper's archived results. Compare output with the FDH subset of results/*.csv, tracking any numerical or flag-selection differences. The standalone packaging checks do not run the full FDH replay because the original event and score inputs are absent from the archive. The author-run replay with the original inputs is documented below and in the dated verification record.

### BankSim and IEEE-CIS

Archived aggregates are included. Historical compare.py can rerun FDH and BankSim, and optionally IEEE-CIS (--ieee), with an explicit --workspace and a new --output directory. The legacy workspace layout is inputs/Persistence/fdh_confirmation.csv, inputs/Persistence/bs140513_032310.csv.zip, inputs/train_transaction.csv.zip for IEEE-CIS, and one matching work/FDH/<run>/run/checkpoints/scores/ directory. Obtain datasets separately from their original providers under their terms; see the manuscript and root EXTENSIONS.md. The IEEE-CIS experiment uses a complete-card/address proxy, not verified customer identity. This legacy path was not executed during packaging.

### Historical simulated-policy checks

    python -B extensions/exploratory_audit/code/policy.py --historical-only --output ../historical_policy_summary

This reconstructs simulated-world summary tables from the three retained historical aggregate CSVs under history/persist_phase1/results. It is separate from the fixed-score policy replay, which needs the old score/CSV layout. Source files for the historical scenario generation/evaluation/recurrence are retained under history/persist_phase1/code; the original CardSim checkout and calibration data, generator runtime, scores and external dependencies (e.g., numba) are required for world-level regeneration. run_archived.py implements the previous undecorated fallback for JIT where applicable. No claim of independent third-party replication or of actual deployment effects follows from these files.

## Archived outputs

- metrics.csv, account_precision.csv: model-level fraud detection and account/history metrics at daily capacities.
- reference.csv, lag.csv, span.csv: observed and expected recurrence, depth and lag summaries.
- v25_selected_exact_check.csv, v25_reference_summary.csv: selected-table arithmetic checks and twelve-fit ranges.
- FDH_Frozen_Score_Tail_Diagnostics.csv: 36 score-tail rows from original expected/results.json.
- paired_metric_diffs.csv, paired_order_summary.csv: all 56 matched model pairs at the listed operating points.
- policy_replay.csv and historical simulated-world summaries: exploratory policy and context sensitivity estimates; some are reproduced from saved aggregates rather than a new run.
- INPUT_MANIFEST.csv: expected external dataset and historical checkpoint fingerprints (all absent from distribution).

See the original VERIFICATION.md for historical primary replay status and root VERIFICATION_1.1.0.md for the incremental test status. The research CLI and standalone audit package are separate releases.

## Amount-partition sensitivity and FDH replay (added 2026-12-29)

The twelve original FDH score arrays and source dataset were verified against the existing input manifest and the historical adapter was rerun. The resulting aggregates are in `extensions/exploratory_audit/history/v26_replay`; `verify_v26_replay.py` compares all five CSVs to the archive and checks the five-bin sensitivity expectation against the old reference. The additional post-hoc grid is `extensions/exploratory_audit/results/amount_partition_sensitivity.csv`. From the package root, regenerate the grid from the original input files, or check the retained outputs without them:

```sh
python -B extensions/exploratory_audit/code/amount_sensitivity.py --data /path/fdh_confirmation.csv --scores /path/scores --output /path/new_sensitivity.csv
python -B extensions/exploratory_audit/code/verify_v26_replay.py
```

Only the original historical scores are eligible for a claim of exact replay; verify their checksums before use. The timestamp conversion in offline_report.py now requests seconds explicitly, rather than assuming pandas stores datetime in nanoseconds. Primary frozen code and archived tables are unchanged.
