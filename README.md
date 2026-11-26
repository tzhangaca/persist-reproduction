# PERSIST reproduction package

Version 1.0.0

This repository accompanies Exposure-Adjusted Auditing of Repeated False Positives in Payment Fraud Detection: PERSIST. It includes the FDH model-training and evaluation workflow, supplementary analysis code, aggregate results and scripts for regenerating the paper's figures and selected tables.

## Installation

The FDH study uses Python 3.10.19. From the extracted package directory, verify the files and create the environment:

```bash
python -B repro/check_package.py
cd environment
conda env create -f environment.yml
conda activate fp_persistence_repro
cd ..
python -m pip install -r environment/requirements-figures.txt
```

The last command is needed only for figures. An existing Python 3.10.19 environment can install `environment/requirements-lock.txt` instead of creating a Conda environment. The original run used macOS arm64; a new installation on another system may produce small numerical differences.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B repro/verify_identity.py
bash repro/run_frozen_tests.sh python
python -B repro/known_answer_test.py
python -B tools/run_frozen_synthetic_demo.py
```

The demo runs the training and evaluation workflow on 800 constructed events. It checks the implementation, not the paper's numerical results. Three historical tests require the original Git history or registration document and are excluded by the frozen-test wrapper.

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

```bash
python -B repro/verify_rq2_exact.py
bash repro/regenerate_manuscript_outputs.sh python
```

The scripts redraw Figures A–E and regenerate selected FDH and robustness tables using the included aggregate results. Outputs are written to a separate temporary directory. To generate the supported FDH table values from a new model run, supply its result file as the second argument to the shell script. Other figures and robustness tables still use the included aggregate data.

## Supplementary analyses

`EXTENSIONS.md` lists the entry points and data requirements for simulations, external datasets and seed sensitivity. These components include historical source and aggregate results; several need additional inputs or the original research checkout for a full rerun. The dated protocols and `frozen_repo/README.md` describe their historical state and are retained unchanged.

## Citation and license

See `CITATION.cff` for the software citation. The author-owned software is licensed under Apache-2.0; see `LICENSE` and `NOTICE.md`. External generators and datasets are obtained separately.
