"""Outcome-blind structural feasibility scan over every frozen Stage H formal seed."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fp_persistence.config import ConfigurationError
from fp_persistence.null_reference import build_context_strata, primary_context_hierarchy
from simulation_validation.src.stage_h import (
    EXPECTED_ENTITY_COUNTS,
    EXPECTED_GRANULARITIES,
    EXPECTED_MECHANISMS,
    ROOT,
    _base_transaction_columns,
    _component_rng,
    component_seed_provenance,
    dataset_seed,
    load_stage_h_config,
)


OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_h_feasibility"
PREFLIGHT_CSV_PATH = OUTPUT_DIR / "stage_h_structural_preflight.csv"
CONDITION_CSV_PATH = OUTPUT_DIR / "stage_h_condition_feasibility.csv"
MECHANISM_CSV_PATH = OUTPUT_DIR / "stage_h_condition_feasibility_by_mechanism.csv"
FAILURE_CSV_PATH = OUTPUT_DIR / "stage_h_failure_seeds.csv"
RESULTS_JSON_PATH = OUTPUT_DIR / "stage_h_structural_preflight.json"
HASHES_PATH = OUTPUT_DIR / "artifact_hashes.json"
TEST_OUTPUT_PATH = OUTPUT_DIR / "test_output.txt"

FORMAL_REPLICATES = 200
MINIMUM_STRATUM_SIZE = 20
KNOWN_FAILURE = {
    "mechanism": "H0_CONTROL",
    "N_e": 250,
    "replicate_id": 103,
    "seed": 202609530103,
    "G": 50,
    "minimum_initial_stratum_size": 17,
    "fallback_used": True,
}

PREFLIGHT_FIELDS = (
    "mechanism", "N_e", "replicate_id", "seed", "G",
    "calibration_transaction_count", "audit_transaction_count",
    "duplicate_quantile_cutpoints", "actual_initial_stratum_count",
    "minimum_initial_stratum_size", "p05_initial_stratum_size",
    "median_initial_stratum_size", "mean_initial_stratum_size",
    "maximum_initial_stratum_size", "number_initial_strata_below_20",
    "fraction_audit_transactions_in_initial_strata_below_20",
    "fallback_used", "feasibility_pass",
)

CONDITION_FIELDS = (
    "N_e", "G", "dataset_count", "failure_count", "failure_rate",
    "fallback_count", "fallback_rate", "minimum_observed_stratum_size",
    "p01_of_minimum_stratum_size", "p05_of_minimum_stratum_size",
    "median_of_minimum_stratum_size", "maximum_number_sparse_strata_in_one_dataset",
    "mean_fraction_transactions_in_sparse_strata",
    "maximum_fraction_transactions_in_sparse_strata", "condition_feasible",
)

MECHANISM_FIELDS = ("mechanism", *CONDITION_FIELDS)

FAILURE_FIELDS = (
    "mechanism", "N_e", "G", "replicate_id", "seed",
    "minimum_initial_stratum_size", "number_initial_strata_below_20",
    "fraction_transactions_in_sparse_strata", "fallback_used",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _structural_periods(
    *, mechanism: str, n_entities: int, replicate_id: int, config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, dict[str, Any]]:
    """Generate only frozen context streams; never initialize the score-noise stream."""
    seed = dataset_seed(config, mechanism, n_entities, replicate_id)
    streams = component_seed_provenance(config, seed)
    base = _base_transaction_columns(n_entities, config)
    if mechanism == "H0_CONTROL":
        entity_context_means = np.zeros(n_entities, dtype=float)
        entity_stream_initialized = False
    elif mechanism == "H1_OMITTED_CONTEXT":
        entity_context_means = _component_rng(streams["entity_context_mean"]).normal(
            0.0, float(config["entity_context_mean_sd"]), size=n_entities,
        )
        entity_stream_initialized = True
    else:
        raise ConfigurationError(f"Unknown Stage H mechanism: {mechanism}")
    repeated_means = np.repeat(entity_context_means, base["exposures"])
    transaction_count = len(base["entity"])
    calibration_noise = _component_rng(streams["calibration_transaction_noise"]).normal(
        0.0, float(config["transaction_context_noise_sd"]), size=transaction_count,
    )
    audit_noise = _component_rng(streams["audit_transaction_noise"]).normal(
        0.0, float(config["transaction_context_noise_sd"]), size=transaction_count,
    )
    metadata = {
        "dataset_seed": seed,
        "entity_context_stream_initialized": entity_stream_initialized,
        "calibration_context_stream_initialized": True,
        "audit_context_stream_initialized": True,
        "score_noise_stream_initialized": False,
        "initialized_component_streams": (
            ["entity_context_mean"] if entity_stream_initialized else []
        ) + ["calibration_transaction_noise", "audit_transaction_noise"],
    }
    return (
        np.exp(repeated_means + calibration_noise),
        np.exp(repeated_means + audit_noise),
        transaction_count,
        metadata,
    )


def _stratum_statistics(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    return {
        "minimum_initial_stratum_size": int(array.min()),
        "p05_initial_stratum_size": float(np.quantile(array, 0.05, method="linear")),
        "median_initial_stratum_size": float(np.median(array)),
        "mean_initial_stratum_size": float(array.mean()),
        "maximum_initial_stratum_size": int(array.max()),
        "number_initial_strata_below_20": int(np.count_nonzero(array < MINIMUM_STRATUM_SIZE)),
    }


def evaluate_structural_dataset(
    *, mechanism: str, n_entities: int, replicate_id: int, config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    calibration_amount, audit_amount, transaction_count, metadata = _structural_periods(
        mechanism=mechanism,
        n_entities=n_entities,
        replicate_id=replicate_id,
        config=config,
    )
    hierarchy = primary_context_hierarchy("sparkov")
    initial_columns = list(hierarchy[0])
    rows: list[dict[str, Any]] = []
    for G in EXPECTED_GRANULARITIES:
        probabilities = np.arange(1, G, dtype=float) / G
        cutpoints = np.quantile(
            calibration_amount, probabilities, method=str(config["quantile_method"]),
        )
        duplicate_cutpoints = len(np.unique(cutpoints)) != G - 1
        labels = np.searchsorted(cutpoints, audit_amount, side="right").astype(int)
        frame = pd.DataFrame({
            "calendar_day": str(config["calendar_day"]),
            "six_hour_block": int(config["six_hour_block"]),
            "amount_bin": labels,
            "coarse_context": str(config["coarse_context"]),
        })
        initial_sizes = frame.groupby(initial_columns, sort=True).size().to_numpy(dtype=int)
        stats = _stratum_statistics(initial_sizes)
        sparse_transaction_count = int(initial_sizes[initial_sizes < MINIMUM_STRATUM_SIZE].sum())
        resolved = build_context_strata(
            frame,
            hierarchy=hierarchy,
            minimum_stratum_size=MINIMUM_STRATUM_SIZE,
        )
        fallback_used = bool((resolved["fallback_level"] != 1).any())
        actual_count = int(len(initial_sizes))
        feasibility_pass = bool(
            not duplicate_cutpoints
            and actual_count == G
            and stats["minimum_initial_stratum_size"] >= MINIMUM_STRATUM_SIZE
            and not fallback_used
        )
        rows.append({
            "mechanism": mechanism,
            "N_e": n_entities,
            "replicate_id": replicate_id,
            "seed": int(metadata["dataset_seed"]),
            "G": G,
            "calibration_transaction_count": transaction_count,
            "audit_transaction_count": transaction_count,
            "duplicate_quantile_cutpoints": duplicate_cutpoints,
            "actual_initial_stratum_count": actual_count,
            **stats,
            "fraction_audit_transactions_in_initial_strata_below_20": (
                sparse_transaction_count / transaction_count
            ),
            "fallback_used": fallback_used,
            "feasibility_pass": feasibility_pass,
        })
    return rows


def _condition_summary(group: pd.DataFrame) -> dict[str, Any]:
    minimums = group["minimum_initial_stratum_size"].to_numpy(dtype=float)
    sparse_fraction = group[
        "fraction_audit_transactions_in_initial_strata_below_20"
    ].to_numpy(dtype=float)
    failure_count = int((~group["feasibility_pass"].astype(bool)).sum())
    fallback_count = int(group["fallback_used"].astype(bool).sum())
    count = len(group)
    return {
        "dataset_count": count,
        "failure_count": failure_count,
        "failure_rate": failure_count / count,
        "fallback_count": fallback_count,
        "fallback_rate": fallback_count / count,
        "minimum_observed_stratum_size": int(minimums.min()),
        "p01_of_minimum_stratum_size": float(np.quantile(minimums, 0.01, method="linear")),
        "p05_of_minimum_stratum_size": float(np.quantile(minimums, 0.05, method="linear")),
        "median_of_minimum_stratum_size": float(np.median(minimums)),
        "maximum_number_sparse_strata_in_one_dataset": int(
            group["number_initial_strata_below_20"].max()
        ),
        "mean_fraction_transactions_in_sparse_strata": float(sparse_fraction.mean()),
        "maximum_fraction_transactions_in_sparse_strata": float(sparse_fraction.max()),
        "condition_feasible": failure_count == 0,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    frame = pd.DataFrame(rows)
    condition_rows: list[dict[str, Any]] = []
    for (n_entities, G), group in frame.groupby(["N_e", "G"], sort=True):
        condition_rows.append({"N_e": int(n_entities), "G": int(G), **_condition_summary(group)})
    mechanism_rows: list[dict[str, Any]] = []
    for (mechanism, n_entities, G), group in frame.groupby(["mechanism", "N_e", "G"], sort=True):
        mechanism_rows.append({
            "mechanism": str(mechanism), "N_e": int(n_entities), "G": int(G),
            **_condition_summary(group),
        })
    return condition_rows, mechanism_rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def refresh_artifact_hashes(*, include_test_output: bool) -> dict[str, Any]:
    paths = [
        PREFLIGHT_CSV_PATH, CONDITION_CSV_PATH, MECHANISM_CSV_PATH,
        FAILURE_CSV_PATH, RESULTS_JSON_PATH,
    ]
    if include_test_output:
        if not TEST_OUTPUT_PATH.exists():
            raise ConfigurationError("Stage H feasibility test output does not exist")
        paths.append(TEST_OUTPUT_PATH)
    result = {
        "sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in paths},
        "test_output_included": include_test_output,
    }
    HASHES_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def run_preflight() -> dict[str, Any]:
    config = load_stage_h_config()
    rows: list[dict[str, Any]] = []
    initialized_stream_sets: set[tuple[str, ...]] = set()
    for n_entities in EXPECTED_ENTITY_COUNTS:
        for mechanism in EXPECTED_MECHANISMS:
            for replicate_id in range(1, FORMAL_REPLICATES + 1):
                dataset_rows = evaluate_structural_dataset(
                    mechanism=mechanism,
                    n_entities=n_entities,
                    replicate_id=replicate_id,
                    config=config,
                )
                rows.extend(dataset_rows)
                expected_streams = (
                    ("calibration_transaction_noise", "audit_transaction_noise")
                    if mechanism == "H0_CONTROL"
                    else ("entity_context_mean", "calibration_transaction_noise", "audit_transaction_noise")
                )
                initialized_stream_sets.add(expected_streams)
    if len(rows) != 3200:
        raise ConfigurationError(f"Structural preflight produced {len(rows)} rather than 3200 rows")
    known = next(
        row for row in rows
        if row["mechanism"] == KNOWN_FAILURE["mechanism"]
        and row["N_e"] == KNOWN_FAILURE["N_e"]
        and row["replicate_id"] == KNOWN_FAILURE["replicate_id"]
        and row["G"] == KNOWN_FAILURE["G"]
    )
    for field, expected in KNOWN_FAILURE.items():
        if known[field] != expected:
            raise ConfigurationError(
                f"Known replicate-103 failure mismatch for {field}: {known[field]!r} != {expected!r}"
            )
    condition_rows, mechanism_rows = summarize(rows)
    failures = [
        {
            "mechanism": row["mechanism"],
            "N_e": row["N_e"],
            "G": row["G"],
            "replicate_id": row["replicate_id"],
            "seed": row["seed"],
            "minimum_initial_stratum_size": row["minimum_initial_stratum_size"],
            "number_initial_strata_below_20": row["number_initial_strata_below_20"],
            "fraction_transactions_in_sparse_strata": row[
                "fraction_audit_transactions_in_initial_strata_below_20"
            ],
            "fallback_used": row["fallback_used"],
        }
        for row in rows if not row["feasibility_pass"]
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(PREFLIGHT_CSV_PATH, rows, PREFLIGHT_FIELDS)
    write_csv(CONDITION_CSV_PATH, condition_rows, CONDITION_FIELDS)
    write_csv(MECHANISM_CSV_PATH, mechanism_rows, MECHANISM_FIELDS)
    write_csv(FAILURE_CSV_PATH, failures, FAILURE_FIELDS)
    result = {
        "stage": "H_STRUCTURAL_FEASIBILITY_PREFLIGHT",
        "scope": "outcome_blind_structural_only",
        "structural_row_count": len(rows),
        "formal_seed_dataset_count": 800,
        "condition_feasibility": condition_rows,
        "condition_feasibility_by_mechanism": mechanism_rows,
        "failure_case_count": len(failures),
        "known_failure_reproduced_exactly": True,
        "known_failure": known,
        "provenance": {
            "stage_h_config_sha256": _sha256(ROOT / "simulation_validation" / "config" / "stage_h.json"),
            "formal_seed_derivation_reused_unchanged": True,
            "initialized_stream_sets": [list(value) for value in sorted(initialized_stream_sets)],
            "score_noise_stream_initialized": False,
            "scientific_outcomes_generated_or_inspected": False,
            "production_initial_key": list(primary_context_hierarchy("sparkov")[0]),
        },
        "interpretation_limit": (
            "Failure rates are observed structural-failure frequencies over the frozen Stage H formal-seed set, "
            "not universal probabilities of failure."
        ),
        "final_scientific_G_grid_declared": False,
    }
    RESULTS_JSON_PATH.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    refresh_artifact_hashes(include_test_output=False)
    return result


def main() -> None:
    result = run_preflight()
    print(json.dumps({
        "failure_case_count": result["failure_case_count"],
        "known_failure_reproduced_exactly": result["known_failure_reproduced_exactly"],
        "output": str(OUTPUT_DIR),
        "structural_row_count": result["structural_row_count"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
