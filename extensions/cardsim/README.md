# CardSim extension

Use the pinned FDH environment with the upstream CardSim dependencies and a Parquet engine. Obtain CardSim at commit `eb8b73cf78a6f3267c219417a79b9d1e4d8c9c5e` and its calibration inputs separately. Pass `frozen_repo` as `--repo`; the importer checks the source hashes.

The generation settings are seed 2026110901, 10,000 payers, 365 days and start date 2023-01-01. Run `generate_cardsim.py`, `structure_check.py`, `fit_model.py` for the three model families and four seeds (20260916, 101, 202, 303), `persistence_run.py` and `summarise.py` in that order. See the individual scripts' `--help` for paths.

From the package root, run the synthetic tests:

```bash
CS_REPO=$(pwd)/frozen_repo python -B -m unittest discover -s extensions/cardsim/tests -v
```

The included aggregate CSVs are the historical results. A new full generation and fit sequence has not been tested from this distribution.
