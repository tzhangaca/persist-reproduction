# PERSIST reproduction package

Version 1.1.0 · 2026-12-29

This package accompanies *Exposure-Adjusted Auditing of Repeated False Positives in Payment Fraud Detection: PERSIST*. It contains the original model-training and evaluation workflow, supplementary analysis code, aggregate results, and scripts for regenerating the paper's figures and selected tables.

If you want to audit repeated false positives using your own labeled transactions and existing screening decisions, use the independent [fp-persistence-audit Python package](https://pypi.org/project/fp-persistence-audit/0.2.0/) (version DOI: [10.5281/zenodo.25773631](https://doi.org/10.5281/zenodo.25773631)). This reproduction package is for checking and rerunning the study.

## Quick start: check the included results

Unzip the archive, open a terminal in the `PERSIST_Reproduction_Package` directory, and run:

```bash
python -B repro/check_package.py
```

The expected status is `PASS`. No external data or scientific dependencies are needed for this check.

To verify selected archived analyses and try the included artificial example, install Python 3.12 (the tested environment uses 3.12.16) and create a separate environment:

```bash
python3.12 -m venv ../persist-exploratory-env
source ../persist-exploratory-env/bin/activate
python -m pip install -r extensions/exploratory_audit/requirements.txt
python -B repro/check_exploratory.py
python -B extensions/exploratory_audit/code/verify_v26_replay.py
```

These commands check synthetic fixtures and reconstruct or compare selected archived tables. They do not retrain models or rerun the original event-level study. The commands in this guide use Bash on macOS/Linux.

## Choose a reproduction workflow

| Goal | Environment and inputs | Where to start |
|---|---|---|
| Check archived exploratory analyses | Python 3.12; bundled aggregates and fixtures | Quick start above |
| Run the primary workflow on a synthetic fixture | Pinned Python 3.10.19; no original dataset | Installation below |
| Rerun the primary FDH experiments | Pinned Python 3.10.19; original generated FDH CSV | FDH study |
| Redraw figures and selected tables | Primary environment and optional plotting dependencies | Figures and tables |
| Rerun exploratory and external-dataset analyses | Separate exploratory environment and required original inputs | [Supplementary workflows](EXTENSIONS.md) |

Raw datasets, fitted models and per-event score checkpoints are not distributed with this package. The FDH generator can recreate the required primary data; other inputs need to be obtained or regenerated as described in the relevant guides. A rerun with newly fitted scores is not the same as a replay of the original historical scores.

## Install and test the primary workflow

The primary FDH study uses Python 3.10.19. Exit the exploratory virtual environment first if you activated it (`deactivate`). From the extracted package directory, using Conda:

```bash
cd environment
conda env create -f environment.yml
conda activate fp_persistence_repro
cd ..
```

If you already have Python 3.10.19, you can instead install `environment/requirements-lock.txt` in a separate environment. The original run used macOS arm64; other platforms and numerical-library builds may produce small differences.

Run the smoke test:

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash repro/smoke_test.sh python
```

The expected last line is `SMOKE_TEST_PASS`. The test exercises the training and evaluation workflow on 800 artificial events (28 model fits), checks a known-answer statistic and compares the bundled expected results against themselves. It does not produce the paper's empirical results. To run the frozen unit tests separately:

```bash
bash repro/run_frozen_tests.sh python
```

Three historical tests require the original Git history or registration document and are excluded by the wrapper. Keep the primary and exploratory environments separate.

## FDH study

Obtain the Fraud Detection Handbook generator at the specified commit. The commands below assume that the generator checkout and the output directory are next to the extracted package.

```bash
git clone https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook.git ../fdh-handbook
git -C ../fdh-handbook checkout --detach 81cf7d1714bb7b2f5b496407d9055d91dc68dc25
mkdir -p ../fdh
python -B repro/regenerate_fdh.py --handbook-repo ../fdh-handbook --output ../fdh/fdh_confirmation.csv
python -B repro/verify_identity.py --data ../fdh/fdh_confirmation.csv
```

The expected CSV contains 1,754,155 events and has SHA-256 `4f04feb3195e896df50f5047020dfbc54592345ed3bf4f064f2e9d6ca2e6153e`. The generator checks the upstream commit, notebook hash and runtime before generating data. An existing CSV with this hash can be used directly. An author-run check from a fresh upstream checkout on November 25, 2026 (Pacific time), using the pinned runtime, regenerated the CSV with the expected SHA-256.

To run the 28 model fits and 30 paired comparisons, create a new output directory and verify the accelerated kernels against the original implementation:

```bash
mkdir ../fdh_replay
python -B tools/stage21_parity.py --write-receipt --receipt ../fdh_replay/parity.json --jsonl ../fdh_replay/parity_events.jsonl
python -B repro/verify_identity.py --data ../fdh/fdh_confirmation.csv --parity-receipt ../fdh_replay/parity.json
python -B tools/supervised_run.py --private-output ../fdh_replay/run --task-timeout-seconds 21600 --heartbeat-timeout-seconds 900 --total-timeout-seconds 172800 --receipt ../fdh_replay/supervisor.json -- python -B repro/run_full_reproduction.py --run --data ../fdh/fdh_confirmation.csv --prereg EMBARGOED_NOT_SUPPLIED --private-output ../fdh_replay/run --acknowledge-private --kernels accelerated --parity-receipt ../fdh_replay/parity.json
python -B tools/rq2_four_track_report.py --run-folder ../fdh_replay/run --out ../fdh_replay/four_tracks
python -B repro/compare_to_published.py --reproduced ../fdh_replay/run/PRIVATE_frozen_results.json --four-tracks ../fdh_replay/four_tracks --out ../fdh_replay/comparison.json
```

For an interrupted run, use `--resume` in place of `--run` with the same inputs and parity receipt. The original kernels can also be selected with `--kernels frozen` without a parity receipt. The registration document is not required for computation; its hash check is omitted in the commands above.

The author reran the study on November 25, 2026 with the original data and pinned runtime. The comparison in `VERIFICATION.md` describes the results and the small Random Forest differences.

## Figures and tables

Activate the primary environment and install the optional figure dependencies:

```bash
python -m pip install -r environment/requirements-figures.txt
python -B repro/verify_rq2_exact.py
bash repro/regenerate_manuscript_outputs.sh python
```

The scripts redraw Figures A–E and regenerate selected FDH and robustness tables using the included aggregate results. Outputs are written to a separate temporary directory. To generate the supported FDH table values from a new model run, supply its result file as the second argument to the shell script. Other figures and robustness tables still use the included aggregate data.

## Supplementary analyses

`EXTENSIONS.md` lists the entry points and data requirements for simulations, external datasets and seed sensitivity. These components include historical source and aggregate results; several need additional inputs or the original research checkout for a full rerun. The dated protocols and `frozen_repo/README.md` describe their historical state and are retained unchanged.

## Package contents

| Directory or file | Contents |
|---|---|
| `environment/` | Pinned primary runtime and optional figure dependencies |
| `repro/`, `tools/` | Verification and reproduction entry points |
| `frozen_repo/`, `configs/` | Original research code and configuration |
| `expected/`, `aggregate_results/` | Recorded results for comparisons and figures |
| `manuscript_outputs/` | Figure scripts, source data and selected tables |
| `extensions/`, `simulation_validation/` | Supplementary analyses and validation |
| `VERIFICATION.md`, `VERIFICATION_1.1.0.md`, `provenance/` | Dated verification records and historical checksums |

Generated outputs should be written outside the extracted package so that its integrity manifest remains valid.

## Version history

Version 1.1.0 adds the exploratory account-level, exposure, concentration and lag analyses, the amount-partition sensitivity grid, aggregate results and explicit-input FDH replay. The primary workflow, frozen source, original expected results and historical verification are unchanged. See [CHANGELOG.md](CHANGELOG.md) for details.

## Citation and license

See `CITATION.cff` for the software citation. The author-owned software is licensed under Apache-2.0; see `LICENSE` and `NOTICE.md`. External generators and datasets are obtained separately.
