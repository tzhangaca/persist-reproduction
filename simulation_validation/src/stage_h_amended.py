"""Formal amended Stage H granularity-sensitivity simulation.

This module preserves the original frozen Stage H seeds and generator while excluding
only the prospectively identified infeasible N_e=250, G=50 scientific condition.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.null_reference import build_context_strata, primary_context_hierarchy
from simulation_validation.src.stage_h import (
    FROZEN_EMPIRICAL_COMMIT,
    MANIFEST_PATH,
    ROOT,
    _assert_frozen_production_sources_unchanged,
    _hash_float_vector,
    _hash_strings,
    assign_calibration_quantile_bins,
    component_seed_provenance,
    dataset_seed,
    generate_dataset,
    weighted_within_stratum_context_sd,
)
from simulation_validation.src.stage_n0 import analytical_oracle


CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_h_amended.json"
ORIGINAL_CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_h.json"
FEASIBILITY_PATH = (
    ROOT / "simulation_validation" / "outputs" / "stage_h_feasibility"
    / "stage_h_structural_preflight.csv"
)
OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_h_amended"
CHECKPOINT_PATH = OUTPUT_DIR / "stage_h_checkpoint.jsonl"
AMENDMENT_PATH = OUTPUT_DIR / "stage_h_amendment.json"
RESULTS_PATH = OUTPUT_DIR / "stage_h_results.json"
REPLICATES_PATH = OUTPUT_DIR / "stage_h_replicates.csv"
PAIRED_PATH = OUTPUT_DIR / "stage_h_paired_replicates.csv"
SUMMARY_PATH = OUTPUT_DIR / "stage_h_summary.csv"
CONTRASTS_PATH = OUTPUT_DIR / "stage_h_paired_contrasts.csv"
SLOPES_PATH = OUTPUT_DIR / "stage_h_granularity_slopes.csv"
COMMON_GRID_PATH = OUTPUT_DIR / "stage_h_common_grid_comparison.csv"
HASHES_PATH = OUTPUT_DIR / "artifact_hashes.json"
TEST_OUTPUT_PATH = OUTPUT_DIR / "test_output.txt"

EXPECTED_ENTITY_COUNTS = (250, 627)
EXPECTED_MECHANISMS = ("H0_CONTROL", "H1_OMITTED_CONTEXT")
EXPECTED_GRIDS = {250: (5, 10, 20), 627: (5, 10, 20, 50)}
COMMON_GRID = (5, 10, 20)
EXPECTED_EXPOSURE_CYCLE = (5, 7, 10, 13, 19)
FORMAL_REPLICATES = 200
EXPECTED_AUDIT_ROWS = 2800
EXPECTED_PAIRED_ROWS = 800
STRUCTURAL_FIELDS = (
    "actual_initial_stratum_count",
    "minimum_initial_stratum_size",
    "p05_initial_stratum_size",
    "median_initial_stratum_size",
    "mean_initial_stratum_size",
    "maximum_initial_stratum_size",
    "number_initial_strata_below_20",
    "fraction_audit_transactions_in_initial_strata_below_20",
    "fallback_used",
)

REPLICATE_FIELDS = (
    "replicate_id", "seed", "component_stream_provenance", "mechanism", "N_e",
    "N_legitimate", "global_K", "G", "actual_initial_stratum_count",
    "minimum_initial_stratum_size", "p05_initial_stratum_size",
    "median_initial_stratum_size", "mean_initial_stratum_size",
    "maximum_initial_stratum_size", "number_initial_strata_below_20",
    "fraction_audit_transactions_in_initial_strata_below_20", "fallback_used",
    "final_stratum_count", "K_s", "P_obs", "exact_mu_cond", "delta",
    "weighted_within_stratum_context_sd", "score_vector_sha256",
    "observed_flag_ids_sha256",
)

PAIRED_FIELDS = (
    "replicate_id", "seed", "component_stream_provenance", "mechanism", "N_e",
    "N_legitimate", "global_K", "P_obs", "score_vector_sha256",
    "observed_flag_ids_sha256", "delta_5", "delta_10", "delta_20", "delta_50",
    "delta_5_minus_delta_10", "delta_10_minus_delta_20",
    "delta_20_minus_delta_50", "delta_5_minus_delta_20",
    "delta_5_minus_delta_50", "granularity_slope", "monotone_nonincreasing",
    "within_sd_5", "within_sd_10", "within_sd_20", "within_sd_50",
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def granularities_for(n_entities: int) -> tuple[int, ...]:
    try:
        return EXPECTED_GRIDS[int(n_entities)]
    except KeyError as exc:
        raise ConfigurationError(f"Unknown amended Stage H N_e: {n_entities}") from exc


def load_stage_h_amended_config() -> dict[str, Any]:
    """Load the amended grid while proving all scientific constants and seeds unchanged."""
    config = _load_json(CONFIG_PATH)
    original = _load_json(ORIGINAL_CONFIG_PATH)
    if tuple(config["entity_counts"]) != EXPECTED_ENTITY_COUNTS:
        raise ConfigurationError("Amended Stage H entity counts changed")
    if tuple(config["mechanisms"]) != EXPECTED_MECHANISMS:
        raise ConfigurationError("Amended Stage H mechanisms changed")
    if int(config["formal_replicates_per_combination"]) != FORMAL_REPLICATES:
        raise ConfigurationError("Amended Stage H replicate count changed")
    actual_grids = {
        int(key): tuple(int(value) for value in values)
        for key, values in config["granularities_by_N_e"].items()
    }
    if actual_grids != EXPECTED_GRIDS:
        raise ConfigurationError("Amended Stage H grid changed")
    if tuple(config["common_cross_scale_grid"]) != COMMON_GRID:
        raise ConfigurationError("Amended Stage H common grid changed")
    if tuple(config["exposure_cycle"]) != EXPECTED_EXPOSURE_CYCLE:
        raise ConfigurationError("Amended Stage H exposure cycle changed")
    unchanged_keys = (
        "calendar_day", "six_hour_block", "coarse_context", "entity_context_mean_sd",
        "transaction_context_noise_sd", "score_noise_sd", "amount_transform",
        "quantile_implementation", "quantile_method", "quantile_probabilities_rule",
        "cutpoint_assignment", "interval_convention", "duplicate_cutpoint_rule",
        "minimum_final_stratum_size", "summary_variance_ddof",
        "normal_interval_multiplier", "base_seed", "mechanism_seed_offsets",
        "N_e_seed_offsets", "replicate_seed_derivation_rule", "component_stream_codes",
        "component_stream_derivation_rule", "frozen_empirical_commit",
    )
    for key in unchanged_keys:
        if config[key] != original[key]:
            raise ConfigurationError(f"Amended Stage H changed frozen field: {key}")
    if float(config["entity_context_mean_sd"]) != 0.75:
        raise ConfigurationError("Entity-context SD must remain 0.75")
    if float(config["score_noise_sd"]) != 0.5:
        raise ConfigurationError("Score-noise SD must remain 0.5")
    if int(config["minimum_final_stratum_size"]) != 20:
        raise ConfigurationError("Minimum stratum size must remain 20")
    formal_seeds = {
        dataset_seed(config, mechanism, n_entities, replicate_id)
        for mechanism in EXPECTED_MECHANISMS
        for n_entities in EXPECTED_ENTITY_COUNTS
        for replicate_id in range(1, FORMAL_REPLICATES + 1)
    }
    if len(formal_seeds) != EXPECTED_PAIRED_ROWS:
        raise ConfigurationError("Formal seeds are not unique")
    return config


def load_feasibility_lookup() -> dict[tuple[str, int, int, int, int], dict[str, Any]]:
    """Read the immutable outcome-blind preflight rows used as the structural oracle."""
    lookup: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
    with FEASIBILITY_PATH.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            key = (
                raw["mechanism"], int(raw["N_e"]), int(raw["replicate_id"]),
                int(raw["seed"]), int(raw["G"]),
            )
            lookup[key] = {
                "actual_initial_stratum_count": int(raw["actual_initial_stratum_count"]),
                "minimum_initial_stratum_size": int(raw["minimum_initial_stratum_size"]),
                "p05_initial_stratum_size": float(raw["p05_initial_stratum_size"]),
                "median_initial_stratum_size": float(raw["median_initial_stratum_size"]),
                "mean_initial_stratum_size": float(raw["mean_initial_stratum_size"]),
                "maximum_initial_stratum_size": int(raw["maximum_initial_stratum_size"]),
                "number_initial_strata_below_20": int(raw["number_initial_strata_below_20"]),
                "fraction_audit_transactions_in_initial_strata_below_20": float(
                    raw["fraction_audit_transactions_in_initial_strata_below_20"]
                ),
                "fallback_used": raw["fallback_used"] == "True",
            }
    if len(lookup) != 3200:
        raise ConfigurationError("Frozen Stage H feasibility artifact is incomplete")
    return lookup


def _initial_support(frame: pd.DataFrame) -> dict[str, Any]:
    hierarchy = primary_context_hierarchy("sparkov")
    sizes = frame.groupby(list(hierarchy[0]), sort=True).size().to_numpy(dtype=int)
    sparse = sizes[sizes < 20]
    return {
        "actual_initial_stratum_count": int(len(sizes)),
        "minimum_initial_stratum_size": int(sizes.min()),
        "p05_initial_stratum_size": float(np.quantile(sizes, 0.05, method="linear")),
        "median_initial_stratum_size": float(np.median(sizes)),
        "mean_initial_stratum_size": float(sizes.mean()),
        "maximum_initial_stratum_size": int(sizes.max()),
        "number_initial_strata_below_20": int(len(sparse)),
        "fraction_audit_transactions_in_initial_strata_below_20": float(
            sparse.sum() / sizes.sum()
        ),
    }


def _assert_structural_reproduction(
    actual: Mapping[str, Any], *, mechanism: str, n_entities: int, replicate_id: int,
    seed: int, G: int, feasibility: Mapping[tuple[str, int, int, int, int], Mapping[str, Any]],
) -> None:
    key = (mechanism, n_entities, replicate_id, seed, G)
    expected = feasibility.get(key)
    if expected is None:
        raise ConfigurationError(f"Missing frozen feasibility row: {key}")
    for field in STRUCTURAL_FIELDS:
        if actual[field] != expected[field]:
            raise ConfigurationError(
                f"Structural reproduction mismatch {key} {field}: "
                f"{actual[field]!r} != {expected[field]!r}"
            )


def evaluate_granularity(
    dataset: Mapping[str, Any], *, mechanism: str, n_entities: int, replicate_id: int,
    G: int, config: Mapping[str, Any],
    feasibility: Mapping[tuple[str, int, int, int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate one amended G and hard-stop unless its preflight structure reproduces."""
    manifest = load_manifest(MANIFEST_PATH)
    _, labels = assign_calibration_quantile_bins(
        dataset["calibration"]["amount"], dataset["audit"]["amount"], G=G, config=config,
    )
    frame = dataset["audit"].copy()
    frame["amount_bin"] = labels
    support = _initial_support(frame)
    resolved = build_context_strata(
        frame,
        hierarchy=primary_context_hierarchy("sparkov"),
        minimum_stratum_size=int(config["minimum_final_stratum_size"]),
    )
    frame = frame.join(resolved)
    support["fallback_used"] = bool((frame["fallback_level"] != 1).any())
    _assert_structural_reproduction(
        support, mechanism=mechanism, n_entities=n_entities, replicate_id=replicate_id,
        seed=int(dataset["seed"]), G=G, feasibility=feasibility,
    )
    if support["fallback_used"]:
        raise ConfigurationError(f"Amended Stage H fallback occurred for G={G}")
    if support["minimum_initial_stratum_size"] < int(config["minimum_final_stratum_size"]):
        raise ConfigurationError(f"Amended Stage H initial stratum below 20 for G={G}")
    final_count = int(frame["final_stratum_id"].nunique())
    if final_count != G:
        raise ConfigurationError(f"Final stratum count {final_count} differs from G={G}")
    k_s = {
        str(key): int(value)
        for key, value in frame.groupby("final_stratum_id", sort=True)["false_positive"].sum().items()
    }
    if sum(k_s.values()) != int(dataset["global_K"]):
        raise ConfigurationError(f"K_s does not sum to global K for G={G}")
    oracle = analytical_oracle(
        frame,
        exposure_min=int(manifest["population"]["primary_legitimate_exposure_min"]),
        exposure_max=int(manifest["population"]["primary_legitimate_exposure_max"]),
        minimum_false_positives=int(manifest["repeat_fp"]["minimum_false_positives"]),
        tolerance=1e-12,
    )
    if oracle["K_s"] != k_s or oracle["eligible_entity_count"] != n_entities:
        raise ConfigurationError(f"Stage N0 oracle received a different G={G} fixture")
    exact_mu = float(oracle["analytical_mu_cond"])
    return {
        "G": G,
        **support,
        "final_stratum_count": final_count,
        "K_s": k_s,
        "P_obs": float(dataset["P_obs"]),
        "exact_mu_cond": exact_mu,
        "delta": float(dataset["P_obs"] - exact_mu),
        "weighted_within_stratum_context_sd": weighted_within_stratum_context_sd(frame),
    }


def _granularity_slope(deltas: Mapping[int, float]) -> float:
    ordered = tuple(sorted(deltas))
    x = np.asarray([math.log2(G / 5) for G in ordered], dtype=float)
    y = np.asarray([deltas[G] for G in ordered], dtype=float)
    centered = x - x.mean()
    return float(np.sum(centered * (y - y.mean())) / np.sum(np.square(centered)))


def evaluate_dataset(
    *, n_entities: int, mechanism: str, replicate_id: int, config: Mapping[str, Any],
    feasibility: Mapping[tuple[str, int, int, int, int], Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate one observed allocation and reuse it across every applicable amended G."""
    dataset = generate_dataset(
        n_entities=n_entities, mechanism=mechanism, replicate_id=replicate_id, config=config,
    )
    expected_seed = dataset_seed(config, mechanism, n_entities, replicate_id)
    if int(dataset["seed"]) != expected_seed:
        raise ConfigurationError("Formal seed provenance changed")
    grids = granularities_for(n_entities)
    granularity_rows = [
        evaluate_granularity(
            dataset, mechanism=mechanism, n_entities=n_entities, replicate_id=replicate_id,
            G=G, config=config, feasibility=feasibility,
        )
        for G in grids
    ]
    common = {
        "replicate_id": replicate_id,
        "seed": int(dataset["seed"]),
        "component_stream_provenance": dataset["component_stream_provenance"],
        "mechanism": mechanism,
        "N_e": n_entities,
        "N_legitimate": len(dataset["audit"]),
        "global_K": int(dataset["global_K"]),
        "score_vector_sha256": dataset["score_vector_sha256"],
        "observed_flag_ids_sha256": dataset["observed_flag_ids_sha256"],
    }
    rows = [{**common, **row} for row in granularity_rows]
    if len({row["P_obs"] for row in rows}) != 1:
        raise ConfigurationError("P_obs changed across amended G")
    if len({row["score_vector_sha256"] for row in rows}) != 1:
        raise ConfigurationError("Score vector changed across amended G")
    if len({row["observed_flag_ids_sha256"] for row in rows}) != 1:
        raise ConfigurationError("Observed flags changed across amended G")
    if len({row["global_K"] for row in rows}) != 1:
        raise ConfigurationError("Global K changed across amended G")
    deltas = {int(row["G"]): float(row["delta"]) for row in rows}
    within = {
        int(row["G"]): float(row["weighted_within_stratum_context_sd"]) for row in rows
    }
    paired: dict[str, Any] = {
        **common,
        "P_obs": float(dataset["P_obs"]),
        **{f"delta_{G}": deltas[G] for G in grids},
        "delta_5_minus_delta_10": deltas[5] - deltas[10],
        "delta_10_minus_delta_20": deltas[10] - deltas[20],
        "delta_5_minus_delta_20": deltas[5] - deltas[20],
        "granularity_slope": _granularity_slope(deltas),
        "monotone_nonincreasing": all(
            deltas[left] >= deltas[right] for left, right in zip(grids, grids[1:])
        ),
        **{f"within_sd_{G}": within[G] for G in grids},
    }
    if n_entities == 627:
        paired.update({
            "delta_20_minus_delta_50": deltas[20] - deltas[50],
            "delta_5_minus_delta_50": deltas[5] - deltas[50],
        })
    return rows, paired


def _checkpoint_key(paired: Mapping[str, Any]) -> tuple[str, int, int]:
    return str(paired["mechanism"]), int(paired["N_e"]), int(paired["replicate_id"])


def load_checkpoints(config_sha256: str) -> dict[tuple[str, int, int], dict[str, Any]]:
    if not CHECKPOINT_PATH.exists():
        return {}
    records: dict[tuple[str, int, int], dict[str, Any]] = {}
    with CHECKPOINT_PATH.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("stage_h_amended_config_sha256") != config_sha256:
                raise ConfigurationError(f"Checkpoint config mismatch at line {line_number}")
            paired = record.get("paired", {})
            expected_rows = len(granularities_for(int(paired["N_e"])))
            if len(record.get("rows", ())) != expected_rows:
                raise ConfigurationError(f"Incomplete checkpoint at line {line_number}")
            key = _checkpoint_key(paired)
            if key in records:
                raise ConfigurationError(f"Duplicate checkpoint: {key}")
            records[key] = record
    return records


def append_checkpoint(record: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _distribution_summary(values: Sequence[float], config: Mapping[str, Any]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if len(array) != FORMAL_REPLICATES or not np.isfinite(array).all():
        raise ConfigurationError("Formal summary input is incomplete or non-finite")
    mean = float(array.mean())
    sd = float(array.std(ddof=int(config["summary_variance_ddof"])))
    se = sd / math.sqrt(len(array))
    multiplier = float(config["normal_interval_multiplier"])
    empirical = np.quantile(array, [0.025, 0.975], method="linear")
    return {
        "mean": mean,
        "median": float(np.median(array)),
        "sd": sd,
        "se": se,
        "normal_95_lower": mean - multiplier * se,
        "normal_95_upper": mean + multiplier * se,
        "empirical_2_5_percentile": float(empirical[0]),
        "empirical_97_5_percentile": float(empirical[1]),
        "proportion_greater_than_zero": float(np.mean(array > 0)),
    }


def build_summaries(
    rows: Sequence[Mapping[str, Any]], paired_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    frame = pd.DataFrame(rows)
    paired = pd.DataFrame(paired_rows)
    summaries: list[dict[str, Any]] = []
    for (mechanism, n_entities, G), group in frame.groupby(["mechanism", "N_e", "G"], sort=True):
        stats = _distribution_summary(group["delta"].to_numpy(dtype=float), config)
        minimums = group["minimum_initial_stratum_size"].to_numpy(dtype=float)
        summaries.append({
            "mechanism": str(mechanism), "N_e": int(n_entities), "G": int(G),
            "replicate_count": len(group), "mean_P_obs": float(group["P_obs"].mean()),
            "mean_exact_mu_cond": float(group["exact_mu_cond"].mean()),
            "mean_delta": stats["mean"], "median_delta": stats["median"],
            "sd_delta": stats["sd"], "SE_mean_delta": stats["se"],
            "normal_95_mean_lower": stats["normal_95_lower"],
            "normal_95_mean_upper": stats["normal_95_upper"],
            "empirical_2_5_percentile_delta": stats["empirical_2_5_percentile"],
            "empirical_97_5_percentile_delta": stats["empirical_97_5_percentile"],
            "mean_weighted_within_stratum_context_sd": float(
                group["weighted_within_stratum_context_sd"].mean()
            ),
            "mean_minimum_initial_stratum_size": float(minimums.mean()),
            "p05_minimum_initial_stratum_size": float(
                np.quantile(minimums, 0.05, method="linear")
            ),
            "minimum_observed_initial_stratum_size": int(minimums.min()),
        })
    contrasts: list[dict[str, Any]] = []
    slopes: list[dict[str, Any]] = []
    monotonicity: list[dict[str, Any]] = []
    for (mechanism, n_entities), group in paired.groupby(["mechanism", "N_e"], sort=True):
        n_entities = int(n_entities)
        fields = ["delta_5_minus_delta_10", "delta_10_minus_delta_20"]
        fields += (["delta_20_minus_delta_50", "delta_5_minus_delta_50"]
                   if n_entities == 627 else ["delta_5_minus_delta_20"])
        for field in fields:
            contrasts.append({
                "mechanism": str(mechanism), "N_e": n_entities, "contrast": field,
                "replicate_count": len(group),
                **_distribution_summary(group[field].to_numpy(dtype=float), config),
            })
        slope_stats = _distribution_summary(group["granularity_slope"].to_numpy(dtype=float), config)
        slopes.append({
            "mechanism": str(mechanism), "N_e": n_entities, "replicate_count": len(group),
            "mean_granularity_slope": slope_stats["mean"],
            "median_granularity_slope": slope_stats["median"],
            "sd_granularity_slope": slope_stats["sd"],
            "SE_mean_granularity_slope": slope_stats["se"],
            "normal_95_mean_lower": slope_stats["normal_95_lower"],
            "normal_95_mean_upper": slope_stats["normal_95_upper"],
            "proportion_granularity_slope_below_zero": float(
                np.mean(group["granularity_slope"].to_numpy(dtype=float) < 0)
            ),
        })
        monotonicity.append({
            "mechanism": str(mechanism), "N_e": n_entities,
            "replicate_count": len(group),
            "proportion_monotone_nonincreasing": float(
                group["monotone_nonincreasing"].astype(bool).mean()
            ),
        })
    common_rows: list[dict[str, Any]] = []
    for (mechanism, n_entities), group in paired.groupby(["mechanism", "N_e"], sort=True):
        stats = _distribution_summary(group["delta_5_minus_delta_20"].to_numpy(dtype=float), config)
        common_rows.append({
            "mechanism": str(mechanism), "N_e": int(n_entities),
            "common_grid": "5,10,20", "replicate_count": len(group),
            "mean_delta_5": float(group["delta_5"].mean()),
            "mean_delta_10": float(group["delta_10"].mean()),
            "mean_delta_20": float(group["delta_20"].mean()),
            "contrast": "delta_5_minus_delta_20",
            "mean": stats["mean"], "median": stats["median"], "sd": stats["sd"],
            "se": stats["se"], "normal_95_lower": stats["normal_95_lower"],
            "normal_95_upper": stats["normal_95_upper"],
            "proportion_greater_than_zero": stats["proportion_greater_than_zero"],
        })
    return summaries, contrasts, slopes, monotonicity, common_rows


def _csv_value(value: Any) -> Any:
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field, "")) for field in fields})


def _ordered_checkpoints(
    checkpoints: Mapping[tuple[str, int, int], Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [
        checkpoints[(mechanism, n_entities, replicate_id)]
        for n_entities in EXPECTED_ENTITY_COUNTS
        for mechanism in EXPECTED_MECHANISMS
        for replicate_id in range(1, FORMAL_REPLICATES + 1)
    ]


def write_amendment_record(config: Mapping[str, Any]) -> dict[str, Any]:
    record = {
        "stage": "H_AMENDED",
        "amendment_timing": "before_any_stage_h_scientific_outcome_was_inspected",
        "basis": config["amendment_basis"],
        "original_grid": {"250": [5, 10, 20, 50], "627": [5, 10, 20, 50]},
        "amended_grid": {"250": [5, 10, 20], "627": [5, 10, 20, 50]},
        "excluded_condition": {"N_e": 250, "G": 50},
        "primary_contrast_unchanged": "H1_OMITTED_CONTEXT N_e=627 delta_5_minus_delta_50",
        "common_cross_scale_grid": [5, 10, 20],
        "original_stop": {
            "mechanism": "H0_CONTROL", "N_e": 250, "replicate_id": 103,
            "seed": 202609530103, "G": 50, "minimum_initial_stratum_size": 17,
        },
        "preserved_scientific_constants": {
            "formal_replicates": 200, "entity_context_mean_sd": 0.75,
            "score_noise_sd": 0.5, "minimum_stratum_size": 20,
            "formal_seed_derivation_unchanged": True,
        },
        "source_sha256": {
            "original_stage_h_config": _sha256(ORIGINAL_CONFIG_PATH),
            "amended_stage_h_config": _sha256(CONFIG_PATH),
            "frozen_feasibility_preflight": _sha256(FEASIBILITY_PATH),
            "implementation_manifest": _sha256(MANIFEST_PATH),
        },
        "prior_artifacts_overwritten": False,
        "unimplemented": ["Stage C", "RQ2 resolution", "power_check"],
    }
    AMENDMENT_PATH.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    return record


def refresh_artifact_hashes(*, include_test_output: bool) -> dict[str, Any]:
    paths = [
        AMENDMENT_PATH, RESULTS_PATH, CHECKPOINT_PATH, REPLICATES_PATH, PAIRED_PATH,
        SUMMARY_PATH, CONTRASTS_PATH, SLOPES_PATH, COMMON_GRID_PATH,
    ]
    if include_test_output:
        if not TEST_OUTPUT_PATH.exists():
            raise ConfigurationError("Stage H amended test output is missing")
        paths.append(TEST_OUTPUT_PATH)
    manifest = {
        "sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in paths},
        "test_output_included": include_test_output,
    }
    HASHES_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return manifest


def verify_completed_outputs(
    checkpoints: Mapping[tuple[str, int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify a completed committed run without rewriting any frozen artifact."""
    if len(checkpoints) != EXPECTED_PAIRED_ROWS:
        raise ConfigurationError("Completed amended Stage H checkpoint count is not 800")
    manifest = _load_json(HASHES_PATH)
    if manifest.get("test_output_included") is not True:
        raise ConfigurationError("Completed artifact manifest does not include test output")
    required = {
        str(path.relative_to(ROOT))
        for path in (
            AMENDMENT_PATH, RESULTS_PATH, CHECKPOINT_PATH, REPLICATES_PATH, PAIRED_PATH,
            SUMMARY_PATH, CONTRASTS_PATH, SLOPES_PATH, COMMON_GRID_PATH, TEST_OUTPUT_PATH,
        )
    }
    recorded = set(manifest.get("sha256", {}))
    if recorded != required:
        raise ConfigurationError("Completed artifact hash manifest has an unexpected file set")
    for relative, expected in manifest["sha256"].items():
        path = ROOT / relative
        if not path.exists() or _sha256(path) != expected:
            raise ConfigurationError(f"Completed amended Stage H artifact hash mismatch: {relative}")
    result = _load_json(RESULTS_PATH)
    if result.get("validation_status") != "PASS":
        raise ConfigurationError("Completed amended Stage H result is not PASS")
    if result.get("formal_dataset_count") != EXPECTED_PAIRED_ROWS:
        raise ConfigurationError("Completed amended Stage H dataset count changed")
    if result.get("audit_level_row_count") != EXPECTED_AUDIT_ROWS:
        raise ConfigurationError("Completed amended Stage H audit-row count changed")
    if not all(result.get("implementation_invariants", {}).values()):
        raise ConfigurationError("Completed amended Stage H invariant is not PASS")
    return result


def finalize_outputs(
    checkpoints: Mapping[tuple[str, int, int], Mapping[str, Any]],
    config: Mapping[str, Any], *, total_runtime_seconds: float,
) -> dict[str, Any]:
    if len(checkpoints) != EXPECTED_PAIRED_ROWS:
        raise ConfigurationError("Amended Stage H checkpoint count is not 800")
    ordered = _ordered_checkpoints(checkpoints)
    rows = [row for record in ordered for row in record["rows"]]
    paired = [record["paired"] for record in ordered]
    if len(rows) != EXPECTED_AUDIT_ROWS or len(paired) != EXPECTED_PAIRED_ROWS:
        raise ConfigurationError("Amended Stage H formal row-count invariant failed")
    if any(int(row["N_e"]) == 250 and int(row["G"]) == 50 for row in rows):
        raise ConfigurationError("Excluded N_e=250,G=50 condition entered scientific outputs")
    summaries, contrasts, slopes, monotonicity, common = build_summaries(rows, paired, config)
    write_csv(REPLICATES_PATH, rows, REPLICATE_FIELDS)
    write_csv(PAIRED_PATH, paired, PAIRED_FIELDS)
    write_csv(SUMMARY_PATH, summaries, tuple(summaries[0]))
    write_csv(CONTRASTS_PATH, contrasts, tuple(contrasts[0]))
    write_csv(SLOPES_PATH, slopes, tuple(slopes[0]))
    write_csv(COMMON_GRID_PATH, common, tuple(common[0]))
    amendment = write_amendment_record(config)
    invariants = {
        "structural_values_reproduced_frozen_feasibility": all(
            bool(record["structural_reproduction_passed"]) for record in ordered
        ),
        "audit_level_row_count_is_2800": len(rows) == EXPECTED_AUDIT_ROWS,
        "paired_row_count_is_800": len(paired) == EXPECTED_PAIRED_ROWS,
        "N_e_250_G_50_not_evaluated": not any(
            int(row["N_e"]) == 250 and int(row["G"]) == 50 for row in rows
        ),
        "P_obs_identical_across_applicable_G": all(
            len({row["P_obs"] for row in record["rows"]}) == 1 for record in ordered
        ),
        "same_score_vector_across_applicable_G": all(
            len({row["score_vector_sha256"] for row in record["rows"]}) == 1
            for record in ordered
        ),
        "same_observed_flags_across_applicable_G": all(
            len({row["observed_flag_ids_sha256"] for row in record["rows"]}) == 1
            for record in ordered
        ),
        "same_global_K_across_applicable_G": all(
            len({row["global_K"] for row in record["rows"]}) == 1 for record in ordered
        ),
        "sum_K_s_equals_global_K": all(
            sum(row["K_s"].values()) == row["global_K"] for row in rows
        ),
        "no_fallback": all(not row["fallback_used"] for row in rows),
        "minimum_initial_stratum_size_at_least_20": all(
            row["minimum_initial_stratum_size"] >= 20 for row in rows
        ),
        "all_summary_groups_have_200_replicates": all(
            row["replicate_count"] == FORMAL_REPLICATES for row in summaries
        ),
        "common_grid_only_5_10_20": all(row["common_grid"] == "5,10,20" for row in common),
        "no_delta_ratio_output": all("ratio" not in key.lower() for key in paired[0]),
        "no_spearman_decision_criterion": True,
    }
    if not all(invariants.values()):
        raise ConfigurationError("Amended Stage H implementation invariant failed")
    primary = next(
        row for row in contrasts
        if row["mechanism"] == "H1_OMITTED_CONTEXT" and row["N_e"] == 627
        and row["contrast"] == "delta_5_minus_delta_50"
    )
    sensitivity = next(
        row for row in contrasts
        if row["mechanism"] == "H1_OMITTED_CONTEXT" and row["N_e"] == 250
        and row["contrast"] == "delta_5_minus_delta_20"
    )
    preliminary_hashes = {
        str(path.relative_to(ROOT)): _sha256(path)
        for path in (
            AMENDMENT_PATH, REPLICATES_PATH, PAIRED_PATH, SUMMARY_PATH,
            CONTRASTS_PATH, SLOPES_PATH, COMMON_GRID_PATH,
        )
    }
    result = {
        "stage": "H_AMENDED",
        "purpose": config["purpose"],
        "validation_status": "PASS",
        "pass_definition": "amended frozen design executed and all implementation invariants passed",
        "scientific_result_sign_used_for_pass_fail": False,
        "formal_dataset_count": len(paired),
        "audit_level_row_count": len(rows),
        "total_formal_runtime_seconds": total_runtime_seconds,
        "primary_scientific_contrast": primary,
        "H1_N_e_250_sensitivity_contrast": sensitivity,
        "summary_by_mechanism_N_e_G": summaries,
        "paired_contrast_summaries": contrasts,
        "granularity_slope_summaries": slopes,
        "monotonicity_summaries": monotonicity,
        "common_grid_comparison": common,
        "implementation_invariants": invariants,
        "artifact_sha256_before_results_and_tests": preliminary_hashes,
        "amendment": amendment,
        "interpretation": {
            "post_confirmatory_method_validation": True,
            "granularity_sensitivity_is_mechanism_identification": False,
            "H1_direct_entity_specific_scoring_term": False,
            "weighted_within_stratum_context_sd_is_descriptive_only": True,
        },
        "provenance": {
            "starting_commit": config["starting_commit"],
            "frozen_empirical_commit": FROZEN_EMPIRICAL_COMMIT,
            "stage_h_amended_config_sha256": _sha256(CONFIG_PATH),
            "frozen_feasibility_preflight_sha256": _sha256(FEASIBILITY_PATH),
            "implementation_manifest_sha256": _sha256(MANIFEST_PATH),
            "analytical_oracle": "simulation_validation.src.stage_n0.analytical_oracle",
            "production_functions": [
                "exact_budget_k", "select_exact_legitimate_fraction",
                "build_context_strata", "compute_repeat_fp_by_entity",
                "compute_persistence_summary",
            ],
        },
        "unimplemented": ["Stage C", "RQ2 resolution", "power_check"],
    }
    RESULTS_PATH.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    refresh_artifact_hashes(include_test_output=False)
    return result


def run_stage_h_amended() -> dict[str, Any]:
    _assert_frozen_production_sources_unchanged()
    config = load_stage_h_amended_config()
    config_hash = _sha256(CONFIG_PATH)
    feasibility = load_feasibility_lookup()
    checkpoints = load_checkpoints(config_hash)
    completed_paths = (
        AMENDMENT_PATH, RESULTS_PATH, REPLICATES_PATH, PAIRED_PATH, SUMMARY_PATH,
        CONTRASTS_PATH, SLOPES_PATH, COMMON_GRID_PATH, HASHES_PATH, TEST_OUTPUT_PATH,
    )
    if len(checkpoints) == EXPECTED_PAIRED_ROWS and all(path.exists() for path in completed_paths):
        return verify_completed_outputs(checkpoints)
    start = time.perf_counter()
    for n_entities in EXPECTED_ENTITY_COUNTS:
        for mechanism in EXPECTED_MECHANISMS:
            for replicate_id in range(1, FORMAL_REPLICATES + 1):
                key = (mechanism, n_entities, replicate_id)
                if key in checkpoints:
                    continue
                rows, paired = evaluate_dataset(
                    n_entities=n_entities, mechanism=mechanism, replicate_id=replicate_id,
                    config=config, feasibility=feasibility,
                )
                record = {
                    "stage_h_amended_config_sha256": config_hash,
                    "structural_reproduction_passed": True,
                    "rows": rows,
                    "paired": paired,
                }
                append_checkpoint(record)
                checkpoints[key] = record
    elapsed = time.perf_counter() - start
    prior_runtime = 0.0
    if RESULTS_PATH.exists():
        prior_runtime = float(_load_json(RESULTS_PATH).get("total_formal_runtime_seconds", 0.0))
    return finalize_outputs(
        checkpoints, config, total_runtime_seconds=prior_runtime + elapsed,
    )


def main() -> None:
    result = run_stage_h_amended()
    print(json.dumps({
        "audit_level_row_count": result["audit_level_row_count"],
        "formal_dataset_count": result["formal_dataset_count"],
        "output": str(RESULTS_PATH),
        "total_formal_runtime_seconds": result["total_formal_runtime_seconds"],
        "validation_status": result["validation_status"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
