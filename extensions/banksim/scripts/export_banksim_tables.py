#!/usr/bin/env python3
"""Flatten immutable per-run JSON into complete model-by-seed-by-population CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    order = {"LogisticRegression": 0, "RandomForest": 1, "LGBM-Base": 2}
    seed_order = {20260916: 0, 101: 1, 202: 2, 303: 3}
    population_order = {"exposure_5_19": 0, "exposure_2_4": 1, "exposure_20_plus": 2}
    rows = []
    for directory in (args.results / "runs").iterdir():
        path = directory / "results.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        for population, values in result["populations"].items():
            interval = values["reference_interval_95"]
            ratio = values["observed_expected_ratio"]
            rows.append({
                "family": result["family"],
                "seed": result["seed"],
                "population": population,
                "exposure_min": values["exposure_min"],
                "exposure_max": values["exposure_max"],
                "status": values["status"],
                "reason": values["reason"],
                "eligible_entity_count": values["eligible_entity_count"],
                "repeated_fp_entity_count": values["repeated_fp_entity_count"],
                "observed_repeat_fp_proportion": values["observed_repeat_fp_proportion"],
                "reference_expectation": values["reference_expectation"],
                "reference_interval_95_low": interval[0] if interval else None,
                "reference_interval_95_high": interval[1] if interval else None,
                "excess_repeat_fp_percentage_points": values["excess_repeat_fp_percentage_points"],
                "observed_expected_ratio_state": ratio["state"],
                "observed_expected_ratio_value": ratio["value"],
                "excess_repeated_fp_entity_count": values["excess_repeated_fp_entity_count"],
                "global_audit_legitimate_n": result["exact_budget"]["global_audit_legitimate_n"],
                "k": result["exact_budget"]["k"],
                "pr_auc": result["metrics"]["pr_auc"],
                "roc_auc": result["metrics"]["roc_auc"],
                "selected_event_ids_sha256": result["exact_budget"]["selected_event_ids_sha256"],
                "audit_score_vector_sha256": result["audit_score_vector_sha256"],
            })
    frame = pd.DataFrame(rows)
    frame["_family"] = frame["family"].map(order)
    frame["_seed"] = frame["seed"].map(seed_order)
    frame["_population"] = frame["population"].map(population_order)
    frame = frame.sort_values(["_family", "_seed", "_population"]).drop(columns=["_family", "_seed", "_population"])
    frame.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
