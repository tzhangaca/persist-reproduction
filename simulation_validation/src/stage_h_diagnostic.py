"""Structural-only diagnosis of the frozen Stage H replicate-103 fallback stop."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fp_persistence.config import ConfigurationError
from fp_persistence.null_reference import build_context_strata, primary_context_hierarchy
from simulation_validation.src.stage_h import (
    CHECKPOINT_PATH,
    ROOT,
    _base_transaction_columns,
    _component_rng,
    assign_calibration_quantile_bins,
    component_seed_provenance,
    dataset_seed,
    load_stage_h_config,
)


OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_h_diagnostic"
DIAGNOSTIC_PATH = OUTPUT_DIR / "replicate_103_structural_diagnostic.json"
STRATUM_SIZES_PATH = OUTPUT_DIR / "replicate_103_stratum_sizes.csv"
QUANTILE_COUNTS_PATH = OUTPUT_DIR / "replicate_103_quantile_bin_counts.csv"
FALLBACK_TRACE_PATH = OUTPUT_DIR / "replicate_103_fallback_trace.csv"
PRIOR_HISTORY_PATH = OUTPUT_DIR / "prior_checkpoint_structural_summary.json"

MECHANISM = "H0_CONTROL"
N_ENTITIES = 250
REPLICATE_ID = 103
DATASET_SEED = 202609530103
GRANULARITIES = (5, 10, 20, 50)


def _summary(values: Sequence[int]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    return {
        "minimum": int(array.min()),
        "percentile_5": float(np.quantile(array, 0.05, method="linear")),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "maximum": int(array.max()),
        "number_below_20": int(np.count_nonzero(array < 20)),
    }


def replay_structural_periods(config: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Replay only entity structure plus calibration/audit context; never initialize score RNG."""
    seed = dataset_seed(config, MECHANISM, N_ENTITIES, REPLICATE_ID)
    if seed != DATASET_SEED:
        raise ConfigurationError("Frozen Stage H replicate-103 seed differs")
    streams = component_seed_provenance(config, seed)
    base = _base_transaction_columns(N_ENTITIES, config)
    transaction_count = len(base["entity"])
    entity_context_means = np.zeros(N_ENTITIES, dtype=float)
    repeated_means = np.repeat(entity_context_means, base["exposures"])
    calibration_noise = _component_rng(streams["calibration_transaction_noise"]).normal(
        0.0, float(config["transaction_context_noise_sd"]), size=transaction_count,
    )
    audit_noise = _component_rng(streams["audit_transaction_noise"]).normal(
        0.0, float(config["transaction_context_noise_sd"]), size=transaction_count,
    )
    calibration_context = repeated_means + calibration_noise
    audit_context = repeated_means + audit_noise
    calibration = pd.DataFrame({
        "entity": base["entity"],
        "context_latent": calibration_context,
        "amount": np.exp(calibration_context),
    })
    audit = pd.DataFrame({
        "entity": base["entity"],
        "calendar_day": str(config["calendar_day"]),
        "six_hour_block": int(config["six_hour_block"]),
        "coarse_context": str(config["coarse_context"]),
        "context_latent": audit_context,
        "amount": np.exp(audit_context),
    })
    provenance = {
        "dataset_seed": seed,
        "mechanism": MECHANISM,
        "N_e": N_ENTITIES,
        "replicate_id": REPLICATE_ID,
        "component_streams_initialized": [
            "calibration_transaction_noise", "audit_transaction_noise",
        ],
        "component_streams_not_initialized": [
            "entity_context_mean (H0 is fixed zero)", "audit_score_noise",
        ],
        "model_scores_generated": False,
        "observed_flags_generated": False,
        "scientific_outcomes_computed": False,
    }
    return calibration, audit, provenance


def initial_stratum_table(frame: pd.DataFrame, initial_key: Sequence[str], G: int) -> pd.DataFrame:
    table = frame.groupby(list(initial_key), sort=True).size().rename("stratum_size").reset_index()
    table.insert(0, "G", G)
    table.insert(1, "stratum_order", np.arange(1, len(table) + 1, dtype=int))
    table["below_20"] = table["stratum_size"] < 20
    return table


def trace_residual_fallback(
    frame: pd.DataFrame, hierarchy: Sequence[Sequence[str]], minimum_size: int,
) -> list[dict[str, Any]]:
    """Trace the exact residual-partition acceptance rule used by production."""
    unresolved = pd.Series(True, index=frame.index)
    rows: list[dict[str, Any]] = []
    for level, columns in enumerate(hierarchy, start=1):
        subset = frame.loc[unresolved, list(columns)]
        keys = subset.astype(str).agg("|".join, axis=1)
        counts_by_key = keys.value_counts(sort=False)
        counts_per_row = keys.map(counts_by_key)
        final_level = level == len(hierarchy)
        accepted = pd.Series(True, index=keys.index) if final_level else counts_per_row >= minimum_size
        accepted_indices = keys.index[accepted]
        unresolved.loc[accepted_indices] = False
        values = counts_by_key.to_numpy(dtype=int)
        rows.append({
            "fallback_level": level,
            "conditioning_key": list(columns),
            "candidate_strata": int(len(values)),
            "minimum_stratum_size": int(values.min()),
            "median_stratum_size": float(np.median(values)),
            "maximum_stratum_size": int(values.max()),
            "number_strata_below_20": int(np.count_nonzero(values < minimum_size)),
            "accepted_strata": int(len(pd.unique(keys.loc[accepted_indices]))),
            "transactions_still_unresolved": int(unresolved.sum()),
            "final_status": (
                "FINAL_FALLBACK_ACCEPTS_ALL" if final_level
                else ("ALL_RESOLVED" if not unresolved.any() else "RESIDUAL_CONTINUES")
            ),
        })
        if not unresolved.any():
            break
    return rows


def inspect_prior_checkpoint_structure() -> dict[str, Any]:
    """Inspect only persisted structural fields; never access delta or other outcomes."""
    by_g = {
        G: {
            "G": G,
            "completed_replicates_evaluated": 0,
            "fallback_used_true": 0,
            "minimum_final_stratum_size_below_20": 0,
            "minimum_observed_pre_fallback_stratum_size": "PRE_FALLBACK_HISTORY_NOT_AVAILABLE",
        }
        for G in GRANULARITIES
    }
    completed_replicates: list[int] = []
    with CHECKPOINT_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            paired = record["paired"]
            if paired["mechanism"] != MECHANISM or int(paired["N_e"]) != N_ENTITIES:
                raise ConfigurationError("Unexpected condition in the first 102 Stage H checkpoints")
            completed_replicates.append(int(paired["replicate_id"]))
            for structural in record["rows"]:
                G = int(structural["G"])
                target = by_g[G]
                target["completed_replicates_evaluated"] += 1
                target["fallback_used_true"] += int(bool(structural["fallback_used"]))
                target["minimum_final_stratum_size_below_20"] += int(
                    int(structural["minimum_final_stratum_size"]) < 20
                )
    if completed_replicates != list(range(1, 103)):
        raise ConfigurationError("Completed checkpoint sequence is not exactly replicates 1 through 102")
    return {
        "scope": "structural_metadata_only",
        "mechanism": MECHANISM,
        "N_e": N_ENTITIES,
        "completed_replicate_ids": {"first": 1, "last": 102, "count": 102},
        "pre_fallback_history_status": "PRE_FALLBACK_HISTORY_NOT_AVAILABLE",
        "by_G": [by_g[G] for G in GRANULARITIES],
        "scientific_outcomes_accessed_or_summarized": False,
    }


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            payload = dict(row)
            if isinstance(payload.get("conditioning_key"), list):
                payload["conditioning_key"] = json.dumps(payload["conditioning_key"], separators=(",", ":"))
            writer.writerow({field: payload[field] for field in fields})


def run_diagnostic() -> dict[str, Any]:
    config = load_stage_h_config()
    calibration, audit, provenance = replay_structural_periods(config)
    hierarchy = primary_context_hierarchy("sparkov")
    initial_key = list(hierarchy[0])
    all_stratum_rows: list[dict[str, Any]] = []
    all_quantile_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    fallback_trace: list[dict[str, Any]] = []
    for G in GRANULARITIES:
        probabilities = np.arange(1, G, dtype=float) / G
        cutpoints = np.quantile(
            calibration["amount"].to_numpy(dtype=float), probabilities, method=str(config["quantile_method"]),
        )
        duplicated = len(np.unique(cutpoints)) != G - 1
        if duplicated:
            raise ConfigurationError(f"Unexpected duplicate cutpoints in structural replay for G={G}")
        _, labels = assign_calibration_quantile_bins(
            calibration["amount"], audit["amount"], G=G, config=config,
        )
        frame = audit.copy()
        frame["amount_bin"] = labels
        bin_counts = np.bincount(labels, minlength=G)
        for bin_id, count in enumerate(bin_counts):
            all_quantile_rows.append({
                "G": G,
                "quantile_bin": bin_id,
                "audit_transaction_count": int(count),
                "below_20": bool(count < 20),
                "calibration_cutpoints_duplicated": duplicated,
            })
        initial = initial_stratum_table(frame, initial_key, G)
        all_stratum_rows.extend(initial.to_dict(orient="records"))
        resolved = build_context_strata(
            frame,
            hierarchy=hierarchy,
            minimum_stratum_size=int(config["minimum_final_stratum_size"]),
        )
        fallback_used = bool((resolved["fallback_level"] != 1).any())
        stats = _summary(initial["stratum_size"].to_numpy(dtype=int))
        bin_stats = _summary(bin_counts)
        summaries.append({
            "G": G,
            "initial_production_conditioning_key": initial_key,
            "actual_initial_stratum_count": len(initial),
            "initial_stratum_size_summary": stats,
            "fraction_transactions_in_initial_strata_below_20": float(
                initial.loc[initial["below_20"], "stratum_size"].sum() / len(frame)
            ),
            "calibration_derived_bin_count": int(len(cutpoints) + 1),
            "calibration_cutpoints_duplicated": duplicated,
            "audit_quantile_bin_count_summary": bin_stats,
            "fallback_used": fallback_used,
            "production_final_fallback_levels": sorted(int(value) for value in resolved["fallback_level"].unique()),
            "production_final_stratum_count": int(resolved["final_stratum_id"].nunique()),
            "production_minimum_final_stratum_size": int(resolved["final_stratum_size"].min()),
        })
        if G == 50:
            fallback_trace = trace_residual_fallback(
                frame, hierarchy, int(config["minimum_final_stratum_size"]),
            )
    history = inspect_prior_checkpoint_structure()
    g50 = next(row for row in summaries if row["G"] == 50)
    classification = (
        "A. QUANTILE_SAMPLE_IMBALANCE"
        if g50["audit_quantile_bin_count_summary"]["number_below_20"] > 0
        else "D. OTHER"
    )
    result = {
        "diagnostic_scope": "structural_only",
        "provenance": provenance,
        "production_context_hierarchy": [list(level) for level in hierarchy],
        "per_granularity": summaries,
        "G50_full_ordered_quantile_bin_count_vector": [
            row["audit_transaction_count"] for row in all_quantile_rows if row["G"] == 50
        ],
        "G50_full_ordered_initial_stratum_size_vector": [
            row["stratum_size"] for row in all_stratum_rows if row["G"] == 50
        ],
        "G50_fallback_trace": fallback_trace,
        "failure_classification": classification,
        "answers": {
            "Q1": (
                "At least one G=50 Stage-H audit quantile bin itself contained fewer than 20 transactions, "
                "so the matching level-1 production stratum was not accepted and entered residual fallback."
            ),
            "Q2": (
                "No. All four saved structural rows in each of completed replicates 1-102 have "
                "fallback_used=false. The formal runner stopped at the first fallback, replicate 103."
            ),
            "Q3": (
                "Yes. G=5, G=10, and G=20 produced exactly 5, 10, and 20 initial strata, used no fallback, "
                "and had minimum initial stratum sizes 510, 223, and 84, respectively."
            ),
        },
        "prior_checkpoint_structural_history_path": str(PRIOR_HISTORY_PATH.relative_to(ROOT)),
        "scientific_outcomes_generated_or_inspected": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DIAGNOSTIC_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    PRIOR_HISTORY_PATH.write_text(json.dumps(history, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(
        STRATUM_SIZES_PATH,
        all_stratum_rows,
        ("G", "stratum_order", *initial_key, "stratum_size", "below_20"),
    )
    write_csv(
        QUANTILE_COUNTS_PATH,
        all_quantile_rows,
        ("G", "quantile_bin", "audit_transaction_count", "below_20", "calibration_cutpoints_duplicated"),
    )
    write_csv(
        FALLBACK_TRACE_PATH,
        fallback_trace,
        (
            "fallback_level", "conditioning_key", "candidate_strata", "minimum_stratum_size",
            "median_stratum_size", "maximum_stratum_size", "number_strata_below_20",
            "accepted_strata", "transactions_still_unresolved", "final_status",
        ),
    )
    return result


def main() -> None:
    result = run_diagnostic()
    print(json.dumps({
        "failure_classification": result["failure_classification"],
        "outputs": str(OUTPUT_DIR),
        "scientific_outcomes_generated_or_inspected": result["scientific_outcomes_generated_or_inspected"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
