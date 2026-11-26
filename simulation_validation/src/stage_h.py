"""Stage H omitted-context and conditioning-granularity sensitivity simulation."""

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
from fp_persistence.operating_point import exact_budget_k, select_exact_legitimate_fraction
from simulation_validation.src.stage_a import _production_summary
from simulation_validation.src.stage_n import exposure_sequence
from simulation_validation.src.stage_n0 import analytical_oracle


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_h.json"
MANIFEST_PATH = ROOT / "configs" / "implementation_manifest.yaml"
OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_h"
PILOT_PATH = OUTPUT_DIR / "runtime_pilot.json"
CHECKPOINT_PATH = OUTPUT_DIR / "stage_h_checkpoint.jsonl"
RESULTS_PATH = OUTPUT_DIR / "stage_h_results.json"
REPLICATES_PATH = OUTPUT_DIR / "stage_h_replicates.csv"
PAIRED_PATH = OUTPUT_DIR / "stage_h_paired_replicates.csv"
SUMMARY_PATH = OUTPUT_DIR / "stage_h_summary.csv"
CONTRASTS_PATH = OUTPUT_DIR / "stage_h_paired_contrasts.csv"
SLOPES_PATH = OUTPUT_DIR / "stage_h_granularity_slopes.csv"
TEST_OUTPUT_PATH = OUTPUT_DIR / "test_output.txt"

EXPECTED_ENTITY_COUNTS = (250, 627)
EXPECTED_MECHANISMS = ("H0_CONTROL", "H1_OMITTED_CONTEXT")
EXPECTED_GRANULARITIES = (5, 10, 20, 50)
EXPECTED_EXPOSURE_CYCLE = (5, 7, 10, 13, 19)
FROZEN_EMPIRICAL_COMMIT = "775286696ce0523555a9c996d5f51843df78ff07"

REPLICATE_FIELDS = (
    "replicate_id", "seed", "component_stream_provenance", "mechanism", "N_e",
    "N_legitimate", "global_K", "G", "final_stratum_count", "minimum_final_stratum_size",
    "fallback_used", "K_s", "P_obs", "exact_mu_cond", "delta",
    "weighted_within_stratum_context_sd", "score_vector_sha256", "observed_flag_ids_sha256",
)

PAIRED_FIELDS = (
    "replicate_id", "seed", "component_stream_provenance", "mechanism", "N_e",
    "N_legitimate", "global_K", "P_obs", "score_vector_sha256", "observed_flag_ids_sha256",
    "delta_5", "delta_10", "delta_20", "delta_50",
    "delta_5_minus_delta_10", "delta_10_minus_delta_20", "delta_20_minus_delta_50",
    "delta_5_minus_delta_50", "granularity_slope", "monotone_nonincreasing_flag",
    "within_sd_5", "within_sd_10", "within_sd_20", "within_sd_50",
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_strings(values: Sequence[str]) -> str:
    payload = "\n".join(values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _hash_float_vector(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def _assert_frozen_production_sources_unchanged() -> None:
    protected = ["src/fp_persistence", "configs/implementation_manifest.yaml", "preregistration"]
    changed = subprocess.run(
        ["git", "diff", "--name-only", FROZEN_EMPIRICAL_COMMIT, "--", *protected],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if changed:
        raise ConfigurationError(f"Frozen empirical files changed: {changed}")


def load_stage_h_config() -> dict[str, Any]:
    """Load and enforce all Stage H constants before any formal output is inspected."""
    config = _load_json(CONFIG_PATH)
    if tuple(config["entity_counts"]) != EXPECTED_ENTITY_COUNTS:
        raise ConfigurationError("Stage H entity counts changed")
    if tuple(config["mechanisms"]) != EXPECTED_MECHANISMS:
        raise ConfigurationError("Stage H mechanisms changed")
    if int(config["formal_replicates_per_combination"]) != 200:
        raise ConfigurationError("Stage H formal replicate count changed")
    if tuple(config["granularities"]) != EXPECTED_GRANULARITIES:
        raise ConfigurationError("Stage H granularity grid changed")
    if tuple(config["exposure_cycle"]) != EXPECTED_EXPOSURE_CYCLE:
        raise ConfigurationError("Stage H exposure cycle changed")
    if float(config["entity_context_mean_sd"]) != 0.75:
        raise ConfigurationError("Stage H entity-context SD changed")
    if float(config["score_noise_sd"]) != 0.5:
        raise ConfigurationError("Stage H score-noise SD changed")
    if int(config["minimum_final_stratum_size"]) != 20:
        raise ConfigurationError("Stage H minimum stratum size changed")
    if config["quantile_method"] != "linear" or config["cutpoint_assignment"] != "numpy.searchsorted(side=right)":
        raise ConfigurationError("Stage H quantile convention changed")
    codes = [int(value) for value in config["component_stream_codes"].values()]
    if len(codes) != len(set(codes)):
        raise ConfigurationError("Stage H component stream codes must be distinct")
    formal_seeds = {
        dataset_seed(config, mechanism, n_entities, replicate_id)
        for mechanism in EXPECTED_MECHANISMS
        for n_entities in EXPECTED_ENTITY_COUNTS
        for replicate_id in range(1, 201)
    }
    if len(formal_seeds) != 800:
        raise ConfigurationError("Stage H formal dataset seeds are not unique")
    return config


def dataset_seed(
    config: Mapping[str, Any], mechanism: str, n_entities: int, replicate_id: int,
    *, base_seed: int | None = None,
) -> int:
    """Apply the frozen formal seed derivation without inspecting any outcome."""
    return (
        int(config["base_seed"] if base_seed is None else base_seed)
        + int(config["mechanism_seed_offsets"][mechanism])
        + int(config["N_e_seed_offsets"][str(n_entities)])
        + int(replicate_id)
    )


def component_seed_provenance(config: Mapping[str, Any], seed: int) -> dict[str, list[int]]:
    """Return distinct SeedSequence entropy vectors for the four logical components."""
    return {
        component: [seed, int(code)]
        for component, code in config["component_stream_codes"].items()
    }


def _component_rng(seed_parts: Sequence[int]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(value) for value in seed_parts]))


def _base_transaction_columns(n_entities: int, config: Mapping[str, Any]) -> dict[str, np.ndarray]:
    exposures = exposure_sequence(n_entities, config["exposure_cycle"])
    entity_values: list[str] = []
    within_values: list[int] = []
    for entity_index, exposure in enumerate(exposures):
        entity_values.extend([f"E{entity_index:04d}"] * exposure)
        within_values.extend(range(exposure))
    return {
        "entity": np.asarray(entity_values, dtype=object),
        "within_entity": np.asarray(within_values, dtype=int),
        "exposures": np.asarray(exposures, dtype=int),
    }


def generate_dataset(
    *, n_entities: int, mechanism: str, replicate_id: int, config: Mapping[str, Any],
    seed_override: int | None = None,
) -> dict[str, Any]:
    """Generate independent calibration/audit periods and supplied audit scores."""
    if mechanism not in EXPECTED_MECHANISMS or n_entities not in EXPECTED_ENTITY_COUNTS:
        raise ConfigurationError("Unknown Stage H formal condition")
    seed = dataset_seed(config, mechanism, n_entities, replicate_id) if seed_override is None else int(seed_override)
    stream_parts = component_seed_provenance(config, seed)
    base = _base_transaction_columns(n_entities, config)
    entity_names = np.asarray([f"E{index:04d}" for index in range(n_entities)], dtype=object)
    if mechanism == "H0_CONTROL":
        entity_context_means = np.zeros(n_entities, dtype=float)
    else:
        entity_context_means = _component_rng(stream_parts["entity_context_mean"]).normal(
            0.0, float(config["entity_context_mean_sd"]), size=n_entities,
        )
    repeated_means = np.repeat(entity_context_means, base["exposures"])
    transaction_count = len(base["entity"])
    calibration_noise = _component_rng(stream_parts["calibration_transaction_noise"]).normal(
        0.0, float(config["transaction_context_noise_sd"]), size=transaction_count,
    )
    audit_noise = _component_rng(stream_parts["audit_transaction_noise"]).normal(
        0.0, float(config["transaction_context_noise_sd"]), size=transaction_count,
    )
    score_noise = _component_rng(stream_parts["audit_score_noise"]).normal(
        0.0, float(config["score_noise_sd"]), size=transaction_count,
    )
    calibration_context = repeated_means + calibration_noise
    audit_context = repeated_means + audit_noise
    calibration_amount = np.exp(calibration_context)
    audit_amount = np.exp(audit_context)
    model_score = audit_context + score_noise
    transaction_ids = np.asarray(
        [
            f"H_{mechanism}_{n_entities}_{replicate_id:03d}_{entity}_T{within:02d}"
            for entity, within in zip(base["entity"], base["within_entity"], strict=True)
        ],
        dtype=object,
    )
    calibration = pd.DataFrame({
        "entity": base["entity"],
        "context_latent": calibration_context,
        "amount": calibration_amount,
    })
    audit = pd.DataFrame({
        "transaction_id": transaction_ids,
        "entity": base["entity"],
        "legitimate": True,
        "calendar_day": str(config["calendar_day"]),
        "six_hour_block": int(config["six_hour_block"]),
        "coarse_context": str(config["coarse_context"]),
        "context_latent": audit_context,
        "amount": audit_amount,
        "model_score": model_score,
    })
    manifest = load_manifest(MANIFEST_PATH)
    operating = manifest["operating_point"]["primary"]
    global_k = exact_budget_k(transaction_count, operating)
    selection = select_exact_legitimate_fraction(
        audit,
        score_column="model_score",
        legitimate_column="legitimate",
        transaction_id_column="transaction_id",
        operating_point_config=operating,
    )
    if selection.k != global_k:
        raise ConfigurationError("Production selection K differs from production exact_budget_k")
    selected_ids = tuple(str(value) for value in selection.transaction_ids)
    selected_set = set(selected_ids)
    audit["false_positive"] = audit["transaction_id"].isin(selected_set).astype(int)
    entity_frame, observed = _production_summary(
        audit,
        exposure_min=int(manifest["population"]["primary_legitimate_exposure_min"]),
        exposure_max=int(manifest["population"]["primary_legitimate_exposure_max"]),
        minimum_false_positives=int(manifest["repeat_fp"]["minimum_false_positives"]),
    )
    if observed.denominator != n_entities or len(entity_frame) != n_entities:
        raise ConfigurationError("Stage H eligible-entity population differs from N_e")
    return {
        "seed": seed,
        "component_stream_provenance": stream_parts,
        "entity_names": entity_names,
        "entity_context_means": entity_context_means,
        "calibration_noise": calibration_noise,
        "audit_noise": audit_noise,
        "score_noise": score_noise,
        "calibration": calibration,
        "audit": audit,
        "selected_ids": selected_ids,
        "global_K": global_k,
        "P_obs": float(observed.proportion),
        "score_vector_sha256": _hash_float_vector(model_score),
        "observed_flag_ids_sha256": _hash_strings(selected_ids),
    }


def assign_calibration_quantile_bins(
    calibration_amount: pd.Series, audit_amount: pd.Series, *, G: int, config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit deterministic calibration quantiles and assign audit values with right insertion."""
    probabilities = np.arange(1, G, dtype=float) / G
    cutpoints = np.quantile(
        calibration_amount.to_numpy(dtype=float),
        probabilities,
        method=str(config["quantile_method"]),
    )
    if len(np.unique(cutpoints)) != G - 1:
        raise ConfigurationError(f"Duplicate quantile cutpoints reduced intended G={G} bins")
    labels = np.searchsorted(cutpoints, audit_amount.to_numpy(dtype=float), side="right")
    if labels.min() != 0 or labels.max() != G - 1:
        raise ConfigurationError(f"Stage H audit data did not occupy all intended G={G} bins")
    return cutpoints, labels.astype(int)


def weighted_within_stratum_context_sd(frame: pd.DataFrame) -> float:
    means = frame.groupby("final_stratum_id")["context_latent"].transform("mean")
    deviations = frame["context_latent"].to_numpy(dtype=float) - means.to_numpy(dtype=float)
    return float(np.sqrt(np.mean(np.square(deviations))))


def evaluate_granularity(
    dataset: Mapping[str, Any], *, G: int, config: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit one unchanged observed allocation at one production-resolved granularity."""
    manifest = load_manifest(MANIFEST_PATH)
    _, labels = assign_calibration_quantile_bins(
        dataset["calibration"]["amount"], dataset["audit"]["amount"], G=G, config=config,
    )
    frame = dataset["audit"].copy()
    frame["amount_bin"] = labels
    resolved = build_context_strata(
        frame,
        hierarchy=primary_context_hierarchy("sparkov"),
        minimum_stratum_size=int(config["minimum_final_stratum_size"]),
    )
    frame = frame.join(resolved)
    fallback_used = bool((frame["fallback_level"] != 1).any())
    minimum_size = int(frame.groupby("final_stratum_id").size().min())
    final_count = int(frame["final_stratum_id"].nunique())
    if fallback_used:
        raise ConfigurationError(f"Stage H sparse-stratum fallback occurred for G={G}")
    if minimum_size < int(config["minimum_final_stratum_size"]):
        raise ConfigurationError(f"Stage H final stratum below 20 transactions for G={G}")
    if final_count != G:
        raise ConfigurationError(f"Stage H final stratum count {final_count} differs from G={G}")
    k_s = {
        str(key): int(value)
        for key, value in frame.groupby("final_stratum_id", sort=True)["false_positive"].sum().items()
    }
    if sum(k_s.values()) != int(dataset["global_K"]):
        raise ConfigurationError(f"Stage H K_s does not sum to global K for G={G}")
    oracle = analytical_oracle(
        frame,
        exposure_min=int(manifest["population"]["primary_legitimate_exposure_min"]),
        exposure_max=int(manifest["population"]["primary_legitimate_exposure_max"]),
        minimum_false_positives=int(manifest["repeat_fp"]["minimum_false_positives"]),
        tolerance=1e-12,
    )
    if oracle["K_s"] != k_s or oracle["eligible_entity_count"] != int(frame["entity"].nunique()):
        raise ConfigurationError(f"Stage N0 analytical oracle received a different G={G} fixture")
    exact_mu = float(oracle["analytical_mu_cond"])
    return {
        "G": G,
        "final_stratum_count": final_count,
        "minimum_final_stratum_size": minimum_size,
        "fallback_used": fallback_used,
        "K_s": k_s,
        "P_obs": float(dataset["P_obs"]),
        "exact_mu_cond": exact_mu,
        "delta": float(dataset["P_obs"] - exact_mu),
        "weighted_within_stratum_context_sd": weighted_within_stratum_context_sd(frame),
    }


def _granularity_slope(deltas: Mapping[int, float]) -> float:
    x = np.asarray([0.0, 1.0, 2.0, math.log2(10.0)], dtype=float)
    y = np.asarray([deltas[value] for value in EXPECTED_GRANULARITIES], dtype=float)
    centered_x = x - x.mean()
    return float(np.sum(centered_x * (y - y.mean())) / np.sum(np.square(centered_x)))


def evaluate_dataset(
    *, n_entities: int, mechanism: str, replicate_id: int, config: Mapping[str, Any],
    seed_override: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate one dataset once and audit its one flag allocation at all four G values."""
    dataset = generate_dataset(
        n_entities=n_entities,
        mechanism=mechanism,
        replicate_id=replicate_id,
        config=config,
        seed_override=seed_override,
    )
    granularity_results = [
        evaluate_granularity(dataset, G=G, config=config) for G in EXPECTED_GRANULARITIES
    ]
    observed_values = {row["P_obs"] for row in granularity_results}
    if observed_values != {dataset["P_obs"]}:
        raise ConfigurationError("Stage H P_obs changed across granularity")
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
    rows = [{**common, **row} for row in granularity_results]
    deltas = {int(row["G"]): float(row["delta"]) for row in granularity_results}
    within = {
        int(row["G"]): float(row["weighted_within_stratum_context_sd"])
        for row in granularity_results
    }
    paired = {
        **common,
        "P_obs": float(dataset["P_obs"]),
        **{f"delta_{G}": deltas[G] for G in EXPECTED_GRANULARITIES},
        "delta_5_minus_delta_10": deltas[5] - deltas[10],
        "delta_10_minus_delta_20": deltas[10] - deltas[20],
        "delta_20_minus_delta_50": deltas[20] - deltas[50],
        "delta_5_minus_delta_50": deltas[5] - deltas[50],
        "granularity_slope": _granularity_slope(deltas),
        "monotone_nonincreasing_flag": deltas[5] >= deltas[10] >= deltas[20] >= deltas[50],
        **{f"within_sd_{G}": within[G] for G in EXPECTED_GRANULARITIES},
    }
    return rows, paired


def _jsonable_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value if not isinstance(value, dict) else value
        for key, value in row.items()
    }


def _checkpoint_key(paired: Mapping[str, Any]) -> tuple[str, int, int]:
    return str(paired["mechanism"]), int(paired["N_e"]), int(paired["replicate_id"])


def load_checkpoints(config_sha256: str) -> dict[tuple[str, int, int], dict[str, Any]]:
    """Load complete valid JSONL checkpoints; never overwrite them during resume."""
    if not CHECKPOINT_PATH.exists():
        return {}
    checkpoints: dict[tuple[str, int, int], dict[str, Any]] = {}
    with CHECKPOINT_PATH.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("stage_h_config_sha256") != config_sha256:
                raise ConfigurationError(f"Checkpoint config mismatch at line {line_number}")
            if len(record.get("rows", ())) != 4:
                raise ConfigurationError(f"Incomplete checkpoint at line {line_number}")
            key = _checkpoint_key(record["paired"])
            if key in checkpoints:
                raise ConfigurationError(f"Duplicate checkpoint for {key}")
            checkpoints[key] = record
    return checkpoints


def append_checkpoint(record: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run_runtime_pilot(*, write_output: bool = True) -> dict[str, Any]:
    config = load_stage_h_config()
    pilot = config["runtime_pilot"]
    start = time.perf_counter()
    for replicate_id in range(1, int(pilot["temporary_replicates"]) + 1):
        pilot_seed = dataset_seed(
            config,
            str(pilot["mechanism"]),
            int(pilot["N_e"]),
            replicate_id,
            base_seed=int(pilot["base_seed"]),
        )
        evaluate_dataset(
            n_entities=int(pilot["N_e"]),
            mechanism=str(pilot["mechanism"]),
            replicate_id=replicate_id,
            config=config,
            seed_override=pilot_seed,
        )
    elapsed = time.perf_counter() - start
    projected = elapsed / int(pilot["temporary_replicates"]) * int(pilot["projected_formal_dataset_count"])
    result = {
        "role": "runtime_only_not_a_scientific_result",
        "N_e": int(pilot["N_e"]),
        "mechanism": str(pilot["mechanism"]),
        "temporary_replicates": int(pilot["temporary_replicates"]),
        "pilot_base_seed": int(pilot["base_seed"]),
        "elapsed_seconds": elapsed,
        "projected_formal_dataset_count": int(pilot["projected_formal_dataset_count"]),
        "projected_runtime_seconds": projected,
        "practicality_ceiling_seconds": float(pilot["practicality_ceiling_seconds"]),
        "practical_to_continue": projected <= float(pilot["practicality_ceiling_seconds"]),
        "pilot_entered_formal_results": False,
    }
    if write_output:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        PILOT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def load_or_run_runtime_pilot() -> dict[str, Any]:
    if not PILOT_PATH.exists():
        return run_runtime_pilot(write_output=True)
    result = _load_json(PILOT_PATH)
    if result.get("role") != "runtime_only_not_a_scientific_result" or result.get("pilot_entered_formal_results"):
        raise ConfigurationError("Existing Stage H runtime pilot is invalid")
    return result


def _distribution_summary(values: np.ndarray, config: Mapping[str, Any]) -> dict[str, Any]:
    count = len(values)
    sd = float(values.std(ddof=int(config["summary_variance_ddof"])))
    se = sd / math.sqrt(count)
    mean = float(values.mean())
    multiplier = float(config["normal_interval_multiplier"])
    empirical = np.quantile(values, [0.025, 0.975], method="linear")
    return {
        "mean": mean,
        "median": float(np.median(values)),
        "sd": sd,
        "se": se,
        "normal_95_lower": mean - multiplier * se,
        "normal_95_upper": mean + multiplier * se,
        "empirical_2_5_percentile": float(empirical[0]),
        "empirical_97_5_percentile": float(empirical[1]),
        "proportion_greater_than_zero": float(np.mean(values > 0)),
    }


def build_summaries(
    rows: Sequence[Mapping[str, Any]], paired_rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    frame = pd.DataFrame(rows)
    paired = pd.DataFrame(paired_rows)
    summary_rows: list[dict[str, Any]] = []
    for (mechanism, n_entities, G), group in frame.groupby(["mechanism", "N_e", "G"], sort=True):
        delta = group["delta"].to_numpy(dtype=float)
        stats = _distribution_summary(delta, config)
        summary_rows.append({
            "mechanism": mechanism,
            "N_e": int(n_entities),
            "G": int(G),
            "replicate_count": len(group),
            "mean_P_obs": float(group["P_obs"].mean()),
            "mean_exact_mu_cond": float(group["exact_mu_cond"].mean()),
            "mean_delta": stats["mean"],
            "median_delta": stats["median"],
            "sd_delta": stats["sd"],
            "SE_mean_delta": stats["se"],
            "normal_95_mean_lower": stats["normal_95_lower"],
            "normal_95_mean_upper": stats["normal_95_upper"],
            "empirical_2_5_percentile_delta": stats["empirical_2_5_percentile"],
            "empirical_97_5_percentile_delta": stats["empirical_97_5_percentile"],
            "mean_weighted_within_stratum_context_sd": float(
                group["weighted_within_stratum_context_sd"].mean()
            ),
        })
    contrast_fields = (
        "delta_5_minus_delta_10", "delta_10_minus_delta_20",
        "delta_20_minus_delta_50", "delta_5_minus_delta_50",
    )
    contrast_rows: list[dict[str, Any]] = []
    slope_rows: list[dict[str, Any]] = []
    for (mechanism, n_entities), group in paired.groupby(["mechanism", "N_e"], sort=True):
        for contrast in contrast_fields:
            stats = _distribution_summary(group[contrast].to_numpy(dtype=float), config)
            contrast_rows.append({
                "mechanism": mechanism,
                "N_e": int(n_entities),
                "contrast": contrast,
                "replicate_count": len(group),
                **stats,
                "proportion_monotone_nonincreasing": float(group["monotone_nonincreasing_flag"].mean()),
            })
        slope = _distribution_summary(group["granularity_slope"].to_numpy(dtype=float), config)
        slope_rows.append({
            "mechanism": mechanism,
            "N_e": int(n_entities),
            "replicate_count": len(group),
            "mean_granularity_slope": slope["mean"],
            "median_granularity_slope": slope["median"],
            "sd_granularity_slope": slope["sd"],
            "SE_mean_granularity_slope": slope["se"],
            "normal_95_mean_lower": slope["normal_95_lower"],
            "normal_95_mean_upper": slope["normal_95_upper"],
            "proportion_granularity_slope_below_zero": float(
                np.mean(group["granularity_slope"].to_numpy(dtype=float) < 0)
            ),
        })
    return summary_rows, contrast_rows, slope_rows


def _csv_value(value: Any) -> Any:
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row[field]) for field in fields})


def finalize_outputs(
    checkpoints: Mapping[tuple[str, int, int], Mapping[str, Any]], config: Mapping[str, Any],
) -> dict[str, Any]:
    expected = len(EXPECTED_MECHANISMS) * len(EXPECTED_ENTITY_COUNTS) * 200
    if len(checkpoints) != expected:
        raise ConfigurationError(f"Stage H checkpoint count {len(checkpoints)} differs from {expected}")
    ordered = [
        checkpoints[(mechanism, n_entities, replicate_id)]
        for n_entities in EXPECTED_ENTITY_COUNTS
        for mechanism in EXPECTED_MECHANISMS
        for replicate_id in range(1, 201)
    ]
    rows = [row for record in ordered for row in record["rows"]]
    paired = [record["paired"] for record in ordered]
    if len(rows) != 3200 or len(paired) != 800:
        raise ConfigurationError("Stage H formal output row count invariant failed")
    summary, contrasts, slopes = build_summaries(rows, paired, config)
    write_csv(REPLICATES_PATH, rows, REPLICATE_FIELDS)
    write_csv(PAIRED_PATH, paired, PAIRED_FIELDS)
    summary_fields = tuple(summary[0])
    contrast_fields = tuple(contrasts[0])
    slope_fields = tuple(slopes[0])
    write_csv(SUMMARY_PATH, summary, summary_fields)
    write_csv(CONTRASTS_PATH, contrasts, contrast_fields)
    write_csv(SLOPES_PATH, slopes, slope_fields)
    artifact_hashes = {
        str(path.relative_to(ROOT)): _sha256(path)
        for path in (REPLICATES_PATH, PAIRED_PATH, SUMMARY_PATH, CONTRASTS_PATH, SLOPES_PATH)
    }
    primary = next(
        row for row in contrasts
        if row["mechanism"] == "H1_OMITTED_CONTEXT"
        and row["N_e"] == 627
        and row["contrast"] == "delta_5_minus_delta_50"
    )
    invariants = {
        "replicate_level_row_count_is_3200": len(rows) == 3200,
        "paired_row_count_is_800": len(paired) == 800,
        "P_obs_identical_across_G": all(
            len({row["P_obs"] for row in record["rows"]}) == 1 for record in ordered
        ),
        "same_score_vector_across_G": all(
            len({row["score_vector_sha256"] for row in record["rows"]}) == 1 for record in ordered
        ),
        "same_observed_flags_across_G": all(
            len({row["observed_flag_ids_sha256"] for row in record["rows"]}) == 1 for record in ordered
        ),
        "sum_K_s_equals_global_K": all(sum(row["K_s"].values()) == row["global_K"] for row in rows),
        "no_fallback": all(not row["fallback_used"] for row in rows),
        "minimum_final_stratum_size_at_least_20": all(
            row["minimum_final_stratum_size"] >= 20 for row in rows
        ),
        "all_summary_groups_have_200_replicates": all(row["replicate_count"] == 200 for row in summary),
    }
    if not all(invariants.values()):
        raise ConfigurationError("Stage H structural invariant failed during finalization")
    result = {
        "stage": "H",
        "purpose": config["purpose"],
        "validation_status": "PASS",
        "pass_definition": "frozen design executed and all implementation invariants passed",
        "scientific_result_sign_used_for_pass_fail": False,
        "formal_dataset_count": len(paired),
        "replicate_level_audit_row_count": len(rows),
        "primary_scientific_contrast": primary,
        "summary_by_mechanism_N_e_G": summary,
        "paired_contrast_summaries": contrasts,
        "granularity_slope_summaries": slopes,
        "implementation_invariants": invariants,
        "artifact_sha256": artifact_hashes,
        "interpretation": {
            "post_confirmatory_method_validation": True,
            "granularity_sensitivity_is_mechanism_identification": False,
            "H1_direct_entity_specific_scoring_term": False,
            "weighted_within_stratum_context_sd_is_descriptive_only": True,
        },
        "provenance": {
            "starting_commit": config["starting_commit"],
            "frozen_empirical_commit": config["frozen_empirical_commit"],
            "stage_h_config_sha256": _sha256(CONFIG_PATH),
            "implementation_manifest_sha256": _sha256(MANIFEST_PATH),
            "analytical_oracle": "simulation_validation.src.stage_n0.analytical_oracle",
            "production_functions": [
                "exact_budget_k", "select_exact_legitimate_fraction", "build_context_strata",
                "compute_repeat_fp_by_entity", "compute_persistence_summary",
            ],
        },
        "unimplemented": ["Stage C", "RQ2 resolution", "power_check"],
    }
    RESULTS_PATH.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    return result


def run_stage_h() -> dict[str, Any]:
    _assert_frozen_production_sources_unchanged()
    config = load_stage_h_config()
    config_hash = _sha256(CONFIG_PATH)
    pilot = load_or_run_runtime_pilot()
    if not pilot["practical_to_continue"]:
        raise SystemExit("Stage H stopped: projected formal runtime exceeds 7200 seconds")
    checkpoints = load_checkpoints(config_hash)
    for n_entities in EXPECTED_ENTITY_COUNTS:
        for mechanism in EXPECTED_MECHANISMS:
            for replicate_id in range(1, 201):
                key = (mechanism, n_entities, replicate_id)
                if key in checkpoints:
                    continue
                rows, paired = evaluate_dataset(
                    n_entities=n_entities,
                    mechanism=mechanism,
                    replicate_id=replicate_id,
                    config=config,
                )
                record = {
                    "stage_h_config_sha256": config_hash,
                    "rows": [_jsonable_row(row) for row in rows],
                    "paired": _jsonable_row(paired),
                }
                append_checkpoint(record)
                checkpoints[key] = record
    return finalize_outputs(checkpoints, config)


def main() -> None:
    result = run_stage_h()
    print(json.dumps({
        "formal_dataset_count": result["formal_dataset_count"],
        "replicate_level_audit_row_count": result["replicate_level_audit_row_count"],
        "validation_status": result["validation_status"],
        "output": str(RESULTS_PATH),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
