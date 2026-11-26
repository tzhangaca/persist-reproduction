"""Stage N correctly specified conditional-null and reference-resolution validation."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.null_reference import (
    build_context_strata,
    primary_context_hierarchy,
    simulate_context_reference,
)
from fp_persistence.operating_point import exact_budget_k
from simulation_validation.src.stage_a import _production_summary
from simulation_validation.src.stage_n0 import analytical_oracle


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_n.json"
MANIFEST_PATH = ROOT / "configs" / "implementation_manifest.yaml"
OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_n"
FIXTURE_OUTPUT_DIR = OUTPUT_DIR / "fixtures"
RESULTS_PATH = OUTPUT_DIR / "stage_n_results.json"
SUMMARY_PATH = OUTPUT_DIR / "stage_n_summary.csv"
RESOLUTION_PATH = OUTPUT_DIR / "stage_n_resolution.csv"
PILOT_PATH = OUTPUT_DIR / "runtime_pilot.json"

EXPECTED_GRID = (10, 25, 50, 100, 250, 627)
EXPECTED_EXPOSURE_CYCLE = (5, 7, 10, 13, 19)
FROZEN_EMPIRICAL_COMMIT = "775286696ce0523555a9c996d5f51843df78ff07"
PRIMARY_ENVIRONMENT = "fraud_detection_handbook"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected a JSON object: {path}")
    return value


def load_stage_n_config() -> dict[str, Any]:
    """Load and validate all predeclared Stage N constants."""
    config = _load_json(CONFIG_PATH)
    if tuple(config["eligible_entity_grid"]) != EXPECTED_GRID:
        raise ConfigurationError("Stage N eligible-entity grid changed")
    if tuple(config["exposure_cycle"]) != EXPECTED_EXPOSURE_CYCLE:
        raise ConfigurationError("Stage N exposure cycle changed")
    if config["environment"] != PRIMARY_ENVIRONMENT:
        raise ConfigurationError("Stage N must use the FDH no-coarse-context hierarchy")
    if int(config["highres_B"]) != 50000 or int(config["production_B"]) != 2000:
        raise ConfigurationError("Stage N reference replicate counts changed")
    if int(config["R_null"]) != 5000:
        raise ConfigurationError("Stage N null-observed replicate count changed")
    if config["quantile_method"] != "linear" or config["quantile_probabilities"] != [0.025, 0.975]:
        raise ConfigurationError("Stage N quantile convention changed")
    for key in ("highres_seeds", "production_seeds", "null_observed_seeds"):
        if set(config[key]) != {str(value) for value in EXPECTED_GRID}:
            raise ConfigurationError(f"Incomplete Stage N seed map: {key}")
    scientific_seeds = [
        int(config["k_s_seed"]),
        *(int(value) for value in config["highres_seeds"].values()),
        *(int(value) for value in config["production_seeds"].values()),
        *(int(value) for value in config["null_observed_seeds"].values()),
    ]
    if len(scientific_seeds) != len(set(scientific_seeds)):
        raise ConfigurationError("Stage N scientific seeds must be distinct")
    if int(config["runtime_pilot"]["seed"]) in scientific_seeds:
        raise ConfigurationError("Runtime-only pilot seed must be separate from scientific seeds")
    return config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def exposure_sequence(n_entities: int, cycle: Sequence[int] = EXPECTED_EXPOSURE_CYCLE) -> tuple[int, ...]:
    """Return the frozen deterministic cyclic exposure assignment."""
    if n_entities <= 0:
        raise ConfigurationError("Stage N requires at least one entity")
    return tuple(int(cycle[index % len(cycle)]) for index in range(n_entities))


def construct_transaction_history(n_entities: int, config: Mapping[str, Any]) -> pd.DataFrame:
    """Construct deterministic histories, then use production residual stratification."""
    exposures = exposure_sequence(n_entities, config["exposure_cycle"])
    days = tuple(str(value) for value in config["calendar_days"])
    if len(days) != 4:
        raise ConfigurationError("Stage N requires exactly four calendar-day groups")
    rows: list[dict[str, Any]] = []
    for entity_index, exposure in enumerate(exposures):
        entity = f"E{entity_index:04d}"
        for within_entity in range(exposure):
            rows.append({
                "transaction_id": f"N{n_entities:03d}_{entity}_T{within_entity:02d}",
                "entity": entity,
                "legitimate": True,
                "calendar_day": days[within_entity % len(days)],
                "six_hour_block": int(config["six_hour_block"]),
                "amount_bin": int(config["amount_bin"]),
                "false_positive": 0,
            })
    frame = pd.DataFrame(rows)
    hierarchy = primary_context_hierarchy(str(config["environment"]))
    manifest = load_manifest(MANIFEST_PATH)
    resolved = build_context_strata(
        frame,
        hierarchy=hierarchy,
        minimum_stratum_size=int(manifest["null_reference"]["minimum_stratum_size"]),
    )
    frame = frame.join(resolved).reset_index(drop=True)
    if frame["transaction_id"].duplicated().any():
        raise ConfigurationError("Stage N transaction IDs are not unique")
    return frame


def _group_positions(frame: pd.DataFrame) -> tuple[tuple[str, np.ndarray], ...]:
    return tuple(
        (str(stratum), indices.to_numpy(dtype=int))
        for stratum, indices in frame.groupby("final_stratum_id", sort=True).groups.items()
    )


def freeze_k_s(
    frame: pd.DataFrame, *, K: int, rng_seed: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Generate K_s once globally, discard selected identities, and retain canonical counts."""
    if K <= 0:
        raise ConfigurationError("Stage N unexpectedly produced K=0")
    rng = np.random.default_rng(rng_seed)
    sampled_positions = rng.choice(len(frame), size=K, replace=False)
    sampled_strata = frame.iloc[sampled_positions]["final_stratum_id"]
    sampled_counts = Counter(str(value) for value in sampled_strata)
    groups = _group_positions(frame)
    k_s = {stratum: int(sampled_counts.get(stratum, 0)) for stratum, _ in groups}
    frozen = frame.copy()
    frozen["false_positive"] = 0
    for stratum, positions in groups:
        count = k_s[stratum]
        if count < 0 or count > len(positions):
            raise ConfigurationError(f"Invalid K_s for {stratum}")
        if count:
            frozen.loc[positions[:count], "false_positive"] = 1
    if sum(k_s.values()) != K:
        raise ConfigurationError("Frozen K_s does not sum to production K")
    return frozen, k_s


def prepare_fixture(
    n_entities: int, config: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build, stratify, budget, and freeze one Stage N fixture."""
    config = load_stage_n_config() if config is None else dict(config)
    manifest = load_manifest(MANIFEST_PATH)
    frame = construct_transaction_history(n_entities, config)
    exposures = exposure_sequence(n_entities, config["exposure_cycle"])
    n_legitimate = len(frame)
    K = exact_budget_k(n_legitimate, manifest["operating_point"]["primary"])
    frozen, k_s = freeze_k_s(frame, K=K, rng_seed=int(config["k_s_seed"]))
    group_sizes = {stratum: int(len(positions)) for stratum, positions in _group_positions(frozen)}
    fallback_levels = sorted(int(value) for value in frozen["fallback_level"].unique())
    structure = {
        "hierarchy": [list(level) for level in primary_context_hierarchy(str(config["environment"]))],
        "final_stratum_count": len(group_sizes),
        "fallback_levels_used": fallback_levels,
        "final_stratum_id_prefixes": sorted({value.split("::", 1)[0] for value in group_sizes}),
    }
    expected_prefix = "L1:calendar_day,six_hour_block,amount_bin"
    if len(group_sizes) != 4 or fallback_levels != [1] or structure["final_stratum_id_prefixes"] != [expected_prefix]:
        raise ConfigurationError("Stage N production conditioning structure differs from the frozen design")
    if min(group_sizes.values()) < int(manifest["null_reference"]["minimum_stratum_size"]):
        raise ConfigurationError("Stage N final stratum has fewer than 20 transactions")
    if sum(k_s.values()) != K or any(k_s[key] > group_sizes[key] for key in k_s):
        raise ConfigurationError("Stage N K_s invariant failed")
    exposure_distribution = {
        str(exposure): int(count) for exposure, count in sorted(Counter(exposures).items())
    }
    metadata = {
        "N_e": n_entities,
        "N_legitimate": n_legitimate,
        "minimum_exposure": min(exposures),
        "median_exposure": float(np.median(np.asarray(exposures, dtype=float))),
        "maximum_exposure": max(exposures),
        "exposure_count_distribution": exposure_distribution,
        "K": K,
        "K_s": k_s,
        "final_stratum_sizes": group_sizes,
        "conditioning_structure": structure,
    }
    return frozen, metadata


def _optimized_repeat_proportion_statistic(
    frame: pd.DataFrame,
) -> tuple[Any, dict[str, int], dict[str, int]]:
    """Build a callback equivalent to production persistence for fixed eligible histories."""
    working = frame.reset_index(drop=True)
    entities = sorted(str(value) for value in working["entity"].unique())
    codes = pd.Categorical(working["entity"].astype(str), categories=entities).codes
    groups = _group_positions(working)
    expected = {
        stratum: int(working.loc[positions, "false_positive"].sum())
        for stratum, positions in groups
    }
    checks = {"replicates": 0}

    def statistic(candidate: pd.DataFrame) -> float:
        flags = candidate["false_positive"].to_numpy(dtype=int, copy=False)
        realized = {stratum: int(flags[positions].sum()) for stratum, positions in groups}
        if realized != expected:
            raise AssertionError("Conditional allocation changed frozen K_s")
        counts = np.bincount(codes, weights=flags, minlength=len(entities))
        checks["replicates"] += 1
        return float(np.count_nonzero(counts >= 2) / len(entities))

    return statistic, expected, checks


def simulate_conditional_values(
    frame: pd.DataFrame, *, replicates: int, rng_seed: int,
) -> dict[str, Any]:
    """Run the unchanged production conditional-permutation mechanism with invariants."""
    statistic, expected_k_s, checks = _optimized_repeat_proportion_statistic(frame)
    reference = simulate_context_reference(
        frame,
        stratum_column="final_stratum_id",
        false_positive_column="false_positive",
        statistic=statistic,
        replicates=replicates,
        rng_seed=rng_seed,
    )
    values = np.asarray(reference.replicates, dtype=float)
    if checks["replicates"] != replicates:
        raise AssertionError("Production permutation callback count mismatch")
    return {
        "values": values,
        "K_s": expected_k_s,
        "preservation_checks": checks["replicates"],
    }


def _finite_z(error: float, standard_error: float) -> float:
    if standard_error > 0:
        return error / standard_error
    if error == 0:
        return 0.0
    return math.copysign(math.inf, error)


def _reference_summary(
    values: np.ndarray, *, exact_mu_cond: float, config: Mapping[str, Any], prefix: str,
) -> dict[str, Any]:
    ddof = int(config["variance_ddof"])
    mean = float(values.mean())
    sd = float(values.std(ddof=ddof))
    mean_se = sd / math.sqrt(len(values))
    lower, upper = (
        float(value)
        for value in np.quantile(
            values,
            config["quantile_probabilities"],
            method=str(config["quantile_method"]),
        )
    )
    error = mean - exact_mu_cond
    return {
        f"{prefix}_B": int(len(values)),
        f"{prefix}_mean": mean,
        f"{prefix}_sd": sd,
        f"{prefix}_mean_SE": mean_se,
        f"{prefix}_mean_error": error,
        f"{prefix}_z": _finite_z(error, mean_se),
        f"{prefix}_interval_lower": lower,
        f"{prefix}_interval_upper": upper,
        f"{prefix}_interval_width": upper - lower,
        f"{prefix}_interval_width_pp": 100.0 * (upper - lower),
    }


def _values_on_entity_grid(values: np.ndarray, n_entities: int, tolerance: float) -> bool:
    scaled = values * n_entities
    return bool(np.all(np.abs(scaled - np.rint(scaled)) <= tolerance))


def validate_callback_against_production(frame: pd.DataFrame, manifest: Mapping[str, Any]) -> None:
    """Verify the optimized callback once against frozen production persistence."""
    statistic, _, _ = _optimized_repeat_proportion_statistic(frame)
    optimized = statistic(frame)
    _, production = _production_summary(
        frame,
        exposure_min=int(manifest["population"]["primary_legitimate_exposure_min"]),
        exposure_max=int(manifest["population"]["primary_legitimate_exposure_max"]),
        minimum_false_positives=int(manifest["repeat_fp"]["minimum_false_positives"]),
    )
    if optimized != float(production.proportion):
        raise ConfigurationError("Stage N statistic callback differs from production persistence")


def run_runtime_pilot(*, write_output: bool = True) -> dict[str, Any]:
    """Time only the N=627 production simulation path and make the predeclared decision."""
    config = load_stage_n_config()
    pilot = config["runtime_pilot"]
    frame, metadata = prepare_fixture(int(pilot["N_e"]), config)
    replicates = int(pilot["replicates"])
    start = time.perf_counter()
    simulation = simulate_conditional_values(
        frame, replicates=replicates, rng_seed=int(pilot["seed"]),
    )
    elapsed = time.perf_counter() - start
    projected_one = elapsed * int(pilot["projection_B"]) / replicates
    projected_all = projected_one * int(pilot["all_fixture_projection_multiplier"])
    practical = projected_all <= float(pilot["practical_max_projected_total_seconds"])
    result = {
        "role": "runtime_only_not_a_scientific_result",
        "N_e": int(pilot["N_e"]),
        "N_legitimate": metadata["N_legitimate"],
        "pilot_replicates": replicates,
        "pilot_seed": int(pilot["seed"]),
        "elapsed_seconds": elapsed,
        "projection_B": int(pilot["projection_B"]),
        "projected_seconds_one_N_e_627_fixture": projected_one,
        "projected_seconds_all_six_fixtures": projected_all,
        "practical_max_projected_total_seconds": float(pilot["practical_max_projected_total_seconds"]),
        "practical_to_continue": practical,
        "K_s_preserved_in_every_pilot_replicate": simulation["preservation_checks"] == replicates,
        "pilot_values_used_in_stage_n_statistics": False,
    }
    if write_output:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        PILOT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def load_or_run_runtime_pilot() -> dict[str, Any]:
    """Resume from one valid runtime-only pilot without rerunning or overwriting it."""
    config = load_stage_n_config()
    expected = config["runtime_pilot"]
    if not PILOT_PATH.exists():
        return run_runtime_pilot(write_output=True)
    result = _load_json(PILOT_PATH)
    required = {
        "role": "runtime_only_not_a_scientific_result",
        "N_e": int(expected["N_e"]),
        "pilot_replicates": int(expected["replicates"]),
        "pilot_seed": int(expected["seed"]),
        "projection_B": int(expected["projection_B"]),
        "practical_max_projected_total_seconds": float(expected["practical_max_projected_total_seconds"]),
        "pilot_values_used_in_stage_n_statistics": False,
    }
    if any(result.get(key) != value for key, value in required.items()):
        raise ConfigurationError("Existing Stage N runtime pilot is inconsistent with frozen config")
    if not result.get("K_s_preserved_in_every_pilot_replicate"):
        raise ConfigurationError("Existing Stage N runtime pilot failed K_s preservation")
    return result


def evaluate_fixture(
    n_entities: int,
    *,
    config: Mapping[str, Any],
    highres_B: int | None = None,
    production_B: int | None = None,
    R_null: int | None = None,
) -> dict[str, Any]:
    """Evaluate one fixture. Count overrides exist only for deterministic unit tests."""
    manifest = load_manifest(MANIFEST_PATH)
    frame, metadata = prepare_fixture(n_entities, config)
    validate_callback_against_production(frame, manifest)
    tolerance = float(config["validation_tolerance"])
    oracle = analytical_oracle(
        frame,
        exposure_min=int(manifest["population"]["primary_legitimate_exposure_min"]),
        exposure_max=int(manifest["population"]["primary_legitimate_exposure_max"]),
        minimum_false_positives=int(manifest["repeat_fp"]["minimum_false_positives"]),
        tolerance=tolerance,
    )
    exact_mu_cond = float(oracle["analytical_mu_cond"])
    if oracle["K_s"] != metadata["K_s"] or oracle["final_stratum_sizes"] != metadata["final_stratum_sizes"]:
        raise ConfigurationError("Analytical oracle did not receive the frozen Stage N structure")
    result: dict[str, Any] = {
        **metadata,
        "exact_mu_cond": exact_mu_cond,
        "analytical_oracle": "validated Stage N0 hypergeometric conditional-mean oracle",
        "unconstrained_delta_lower_bound": -exact_mu_cond,
        "unconstrained_delta_upper_bound": 1.0 - exact_mu_cond,
        "unconstrained_delta_bounds_label": "mathematical envelope implied only by 0 <= P_obs <= 1",
        "persistence_grid_step": 1.0 / n_entities,
        "persistence_grid_step_pp": 100.0 / n_entities,
        "persistence_grid_definition": (
            "P_obs is an integer repeat-entity count divided by N_e, so observed values lie on an "
            "arithmetic grid with spacing 1/N_e; not every grid point is claimed to be conditionally "
            "attainable under fixed K and K_s"
        ),
        "attainable_step": 1.0 / n_entities,
        "attainable_step_pp": 100.0 / n_entities,
        "legacy_grid_step_aliases": {
            "attainable_step": "alias of persistence_grid_step retained for backward compatibility",
            "attainable_step_pp": "alias of persistence_grid_step_pp retained for backward compatibility",
        },
        "scientific_seeds": {
            "K_s": int(config["k_s_seed"]),
            "highres": int(config["highres_seeds"][str(n_entities)]),
            "production": int(config["production_seeds"][str(n_entities)]),
            "null_observed": int(config["null_observed_seeds"][str(n_entities)]),
        },
    }
    counts = {
        "highres": int(config["highres_B"] if highres_B is None else highres_B),
        "production": int(config["production_B"] if production_B is None else production_B),
        "null": int(config["R_null"] if R_null is None else R_null),
    }
    expected_k_s = metadata["K_s"]

    highres_simulation = simulate_conditional_values(
        frame,
        replicates=counts["highres"],
        rng_seed=int(config["highres_seeds"][str(n_entities)]),
    )
    if highres_simulation["K_s"] != expected_k_s:
        raise ConfigurationError("High-resolution simulation did not use frozen K_s")
    highres_values = highres_simulation["values"]
    if not _values_on_entity_grid(highres_values, n_entities, tolerance):
        raise ConfigurationError("High-resolution P_obs values are off the 1/N_e grid")
    result.update(_reference_summary(highres_values, exact_mu_cond=exact_mu_cond, config=config, prefix="highres"))
    result["unique_P_values_observed_in_highres"] = int(len(np.unique(highres_values)))
    result["grid_steps_spanned"] = result["highres_interval_width"] / result["persistence_grid_step"]
    result["relative_interval_width"] = (
        result["highres_interval_width"] / exact_mu_cond if exact_mu_cond > 0 else None
    )
    lower = result["highres_interval_lower"]
    upper = result["highres_interval_upper"]
    highres_outside = (highres_values < lower) | (highres_values > upper)
    result["highres_empirical_outside_interval_count"] = int(highres_outside.sum())
    result["highres_empirical_outside_interval_rate"] = float(highres_outside.mean())
    result["highres_K_s_preservation_checks"] = highres_simulation["preservation_checks"]
    if abs(result["highres_z"]) > float(config["diagnostic_absolute_z_max"]):
        result["validation_status"] = "FAIL_HIGHRES_Z"
        return result

    production_simulation = simulate_conditional_values(
        frame,
        replicates=counts["production"],
        rng_seed=int(config["production_seeds"][str(n_entities)]),
    )
    if production_simulation["K_s"] != expected_k_s:
        raise ConfigurationError("Production simulation did not use frozen K_s")
    production_values = production_simulation["values"]
    if not _values_on_entity_grid(production_values, n_entities, tolerance):
        raise ConfigurationError("Production P_obs values are off the 1/N_e grid")
    result.update(
        _reference_summary(production_values, exact_mu_cond=exact_mu_cond, config=config, prefix="production")
    )
    result["production_K_s_preservation_checks"] = production_simulation["preservation_checks"]
    if abs(result["production_z"]) > float(config["diagnostic_absolute_z_max"]):
        result["validation_status"] = "FAIL_PRODUCTION_Z"
        return result

    null_simulation = simulate_conditional_values(
        frame,
        replicates=counts["null"],
        rng_seed=int(config["null_observed_seeds"][str(n_entities)]),
    )
    if null_simulation["K_s"] != expected_k_s:
        raise ConfigurationError("Null-observed simulation did not use frozen K_s")
    observed_values = null_simulation["values"]
    if not _values_on_entity_grid(observed_values, n_entities, tolerance):
        raise ConfigurationError("Null-generated P_obs values are off the 1/N_e grid")
    deltas = observed_values - exact_mu_cond
    mean_delta = float(deltas.mean())
    sd_delta = float(deltas.std(ddof=int(config["variance_ddof"])))
    se_delta = sd_delta / math.sqrt(len(deltas))
    normal_lower = mean_delta - 1.96 * se_delta
    normal_upper = mean_delta + 1.96 * se_delta
    observed_outside = (observed_values < lower) | (observed_values > upper)
    result.update({
        "R_null": int(len(deltas)),
        "mean_delta": mean_delta,
        "sd_delta": sd_delta,
        "SE_mean_delta": se_delta,
        "z_mean_delta": _finite_z(mean_delta, se_delta),
        "mean_delta_95_lower": normal_lower,
        "mean_delta_95_upper": normal_upper,
        "mean_delta_95_contains_zero": normal_lower <= 0.0 <= normal_upper,
        "observed_outside_highres_interval_count": int(observed_outside.sum()),
        "observed_outside_highres_interval_rate": float(observed_outside.mean()),
        "outside_rate_interpretation": (
            "proportion of null-generated observed allocations falling outside the 95% permutation reference interval"
        ),
        "null_observed_K_s_preservation_checks": null_simulation["preservation_checks"],
    })
    checks = {
        "four_disjoint_final_strata": metadata["conditioning_structure"]["final_stratum_count"] == 4,
        "production_level_one_structure": metadata["conditioning_structure"]["fallback_levels_used"] == [1],
        "every_final_stratum_at_least_20": min(metadata["final_stratum_sizes"].values()) >= 20,
        "sum_K_s_equals_K": sum(metadata["K_s"].values()) == metadata["K"],
        "every_K_s_within_stratum": all(
            0 <= metadata["K_s"][key] <= metadata["final_stratum_sizes"][key]
            for key in metadata["K_s"]
        ),
        "analytical_oracle_used_frozen_K_s": oracle["K_s"] == expected_k_s,
        "highres_preserved_K_s": highres_simulation["preservation_checks"] == counts["highres"],
        "production_preserved_K_s": production_simulation["preservation_checks"] == counts["production"],
        "null_observed_preserved_K_s": null_simulation["preservation_checks"] == counts["null"],
        "highres_values_on_1_over_N_e_grid": _values_on_entity_grid(highres_values, n_entities, tolerance),
        "production_values_on_1_over_N_e_grid": _values_on_entity_grid(production_values, n_entities, tolerance),
        "null_observed_values_on_1_over_N_e_grid": _values_on_entity_grid(observed_values, n_entities, tolerance),
        "abs_highres_z_at_most_3": abs(result["highres_z"]) <= float(config["diagnostic_absolute_z_max"]),
        "abs_production_z_at_most_3": abs(result["production_z"]) <= float(config["diagnostic_absolute_z_max"]),
        "abs_z_mean_delta_at_most_3": abs(result["z_mean_delta"]) <= float(config["diagnostic_absolute_z_max"]),
    }
    result["validation_checks"] = checks
    result["validation_status"] = "PASS" if all(checks.values()) else "FAIL"
    return result


SUMMARY_FIELDS = (
    "N_e", "N_legitimate", "minimum_exposure", "median_exposure", "maximum_exposure",
    "exposure_count_distribution", "K", "K_s", "final_stratum_sizes", "exact_mu_cond",
    "unconstrained_delta_lower_bound", "unconstrained_delta_upper_bound",
    "highres_B", "highres_mean", "highres_mean_SE", "highres_z",
    "highres_interval_lower", "highres_interval_upper", "highres_interval_width_pp",
    "production_B", "production_mean", "production_mean_SE", "production_z",
    "production_interval_lower", "production_interval_upper", "production_interval_width_pp",
    "R_null", "mean_delta", "SE_mean_delta", "z_mean_delta", "mean_delta_95_lower",
    "mean_delta_95_upper", "mean_delta_95_contains_zero",
    "highres_empirical_outside_interval_rate", "observed_outside_highres_interval_rate",
    "persistence_grid_step", "persistence_grid_step_pp", "attainable_step_pp",
    "grid_steps_spanned", "unique_P_values_observed_in_highres",
    "relative_interval_width", "validation_status",
)

RESOLUTION_FIELDS = (
    "N_e", "N_legitimate", "persistence_grid_step", "persistence_grid_step_pp",
    "attainable_step_pp", "highres_interval_width_pp",
    "grid_steps_spanned", "unique_P_values_observed_in_highres", "relative_interval_width",
)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def _aggregate_result(config: Mapping[str, Any], fixtures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    complete = len(fixtures) == len(EXPECTED_GRID)
    all_pass = complete and all(row.get("validation_status") == "PASS" for row in fixtures)
    structures = [row.get("conditioning_structure") for row in fixtures]
    same_structure_type = all(
        structure == structures[0] for structure in structures[1:]
    ) if structures else True
    status = "PASS" if all_pass and same_structure_type else ("INCOMPLETE" if not complete else "FAIL")
    return {
        "stage": "N",
        "purpose": config["purpose"],
        "validation_status": status,
        "completed_N_e": [int(row["N_e"]) for row in fixtures],
        "conditioning_structure_type_identical_across_completed_fixtures": same_structure_type,
        "fixtures": list(fixtures),
        "interpretation_limits": {
            "post_confirmatory_method_validation": True,
            "universal_minimum_entity_count_inferred": False,
            "universal_power_threshold_inferred": False,
            "universal_sample_size_requirement_inferred": False,
            "highres_interval_is_confidence_interval_for_delta_realized": False,
        },
        "provenance": {
            "frozen_empirical_commit": FROZEN_EMPIRICAL_COMMIT,
            "starting_stage_n0_commit": config["starting_stage_n0_commit"],
            "stage_n_config_sha256": _sha256(CONFIG_PATH),
            "implementation_manifest_sha256": _sha256(MANIFEST_PATH),
            "production_conditional_permutation_function": "fp_persistence.null_reference.simulate_context_reference",
            "analytical_oracle_function": "simulation_validation.src.stage_n0.analytical_oracle",
            "frozen_empirical_sources_modified": False,
        },
        "unimplemented": ["Stage H", "Stage C", "RQ2 resolution", "power_check"],
    }


def write_aggregate(config: Mapping[str, Any], fixtures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    aggregate = _aggregate_result(config, fixtures)
    RESULTS_PATH.write_text(
        json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(SUMMARY_PATH, fixtures, SUMMARY_FIELDS)
    resolution_rows = [row for row in fixtures if "highres_interval_width_pp" in row]
    _write_csv(RESOLUTION_PATH, resolution_rows, RESOLUTION_FIELDS)
    return aggregate


def _fixture_checkpoint_path(n_entities: int) -> Path:
    return FIXTURE_OUTPUT_DIR / f"n_{n_entities}.json"


def _load_valid_checkpoint(n_entities: int, config_sha256: str) -> dict[str, Any] | None:
    path = _fixture_checkpoint_path(n_entities)
    if not path.exists():
        return None
    checkpoint = _load_json(path)
    if checkpoint.get("N_e") != n_entities or checkpoint.get("stage_n_config_sha256") != config_sha256:
        raise ConfigurationError(f"Existing Stage N checkpoint is inconsistent: {path}")
    if checkpoint.get("validation_status") != "PASS":
        raise ConfigurationError(f"Existing Stage N checkpoint is not a completed PASS: {path}")
    return checkpoint


def run_stage_n() -> dict[str, Any]:
    """Run the pilot and all six recoverable Stage N fixtures sequentially."""
    _assert_frozen_production_sources_unchanged()
    config = load_stage_n_config()
    config_sha256 = _sha256(CONFIG_PATH)
    pilot = load_or_run_runtime_pilot()
    if not pilot["practical_to_continue"]:
        raise SystemExit("Stage N stopped: projected B=50000 runtime is impractical")
    FIXTURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fixtures: list[dict[str, Any]] = []
    reference_structure: dict[str, Any] | None = None
    for n_entities in EXPECTED_GRID:
        checkpoint = _load_valid_checkpoint(n_entities, config_sha256)
        if checkpoint is None:
            fixture = evaluate_fixture(n_entities, config=config)
            fixture["stage_n_config_sha256"] = config_sha256
            checkpoint_path = _fixture_checkpoint_path(n_entities)
            checkpoint_path.write_text(
                json.dumps(fixture, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        else:
            fixture = checkpoint
        structure = fixture["conditioning_structure"]
        if reference_structure is None:
            reference_structure = structure
        elif structure != reference_structure:
            fixtures.append(fixture)
            write_aggregate(config, fixtures)
            raise SystemExit("Stage N stopped: conditioning structure differs materially across fixtures")
        fixtures.append(fixture)
        aggregate = write_aggregate(config, fixtures)
        if fixture.get("validation_status") != "PASS":
            raise SystemExit(f"Stage N stopped after N_e={n_entities}: {fixture['validation_status']}")
    return aggregate


def main() -> None:
    result = run_stage_n()
    print(json.dumps({
        "stage": result["stage"],
        "completed_N_e": result["completed_N_e"],
        "validation_status": result["validation_status"],
        "output": str(RESULTS_PATH),
    }, indent=2, sort_keys=True))
    if result["validation_status"] != "PASS":
        raise SystemExit("Stage N validation did not pass")


if __name__ == "__main__":
    main()
