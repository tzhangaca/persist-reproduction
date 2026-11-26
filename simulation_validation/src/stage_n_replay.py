"""Deterministically recover the frozen Stage N R_null streams and finalize diagnostics."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fp_persistence.config import ConfigurationError
from simulation_validation.src.stage_n import (
    CONFIG_PATH,
    EXPECTED_GRID,
    OUTPUT_DIR,
    RESOLUTION_PATH,
    RESULTS_PATH,
    ROOT,
    SUMMARY_PATH,
    _finite_z,
    _group_positions,
    construct_transaction_history,
    load_stage_n_config,
    simulate_conditional_values,
)


STARTING_COMMIT = "fa3116beebe3b2d38a79edeb17b31797a24075fd"
FROZEN_RESULTS_SHA256 = "237e2c20c6e0c8a82b0ec7755d52127973aabd365914dde3670845783198ebfa"
REPLAY_TOLERANCE = 1e-15
DRAW_DIR = OUTPUT_DIR / "r_null_draws"
HASH_MANIFEST_PATH = DRAW_DIR / "sha256_manifest.json"

FROZEN_AGGREGATE_FIELDS = (
    "mean_delta",
    "sd_delta",
    "SE_mean_delta",
    "z_mean_delta",
    "mean_delta_95_lower",
    "mean_delta_95_upper",
    "mean_delta_95_contains_zero",
    "observed_outside_highres_interval_count",
    "observed_outside_highres_interval_rate",
)

FINALIZATION_FIELDS = (
    "persistence_grid_step",
    "persistence_grid_step_pp",
    "observed_outside_production_interval_count",
    "observed_outside_production_interval_rate",
    "production_minus_highres_lower_pp",
    "production_minus_highres_upper_pp",
    "production_minus_highres_width_pp",
    "absolute_lower_endpoint_difference_pp",
    "absolute_upper_endpoint_difference_pp",
    "r_null_replay_validation_maximum_numerical_discrepancy",
    "r_null_draws_path",
    "r_null_draws_sha256",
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


def _fixture_map(results: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    fixtures = {int(row["N_e"]): row for row in results["fixtures"]}
    if tuple(sorted(fixtures)) != EXPECTED_GRID:
        raise ConfigurationError("Frozen Stage N result grid differs from the required grid")
    return fixtures


def reconstruct_frozen_fixture(
    frozen: Mapping[str, Any], config: Mapping[str, Any],
) -> pd.DataFrame:
    """Rebuild deterministic histories and apply saved K_s without invoking any RNG."""
    n_entities = int(frozen["N_e"])
    frame = construct_transaction_history(n_entities, config)
    groups = _group_positions(frame)
    actual_sizes = {stratum: int(len(positions)) for stratum, positions in groups}
    expected_sizes = {str(key): int(value) for key, value in frozen["final_stratum_sizes"].items()}
    if actual_sizes != expected_sizes or len(frame) != int(frozen["N_legitimate"]):
        raise ConfigurationError(f"Frozen fixture structure mismatch for N_e={n_entities}")
    expected_k_s = {str(key): int(value) for key, value in frozen["K_s"].items()}
    if set(expected_k_s) != set(actual_sizes):
        raise ConfigurationError(f"Frozen K_s keys mismatch for N_e={n_entities}")
    if sum(expected_k_s.values()) != int(frozen["K"]):
        raise ConfigurationError(f"Frozen K_s sum mismatch for N_e={n_entities}")
    reconstructed = frame.copy()
    reconstructed["false_positive"] = 0
    for stratum, positions in groups:
        count = expected_k_s[stratum]
        if not 0 <= count <= len(positions):
            raise ConfigurationError(f"Frozen K_s is outside its stratum for N_e={n_entities}")
        if count:
            reconstructed.loc[positions[:count], "false_positive"] = 1
    realized_k_s = {
        stratum: int(reconstructed.loc[positions, "false_positive"].sum())
        for stratum, positions in groups
    }
    if realized_k_s != expected_k_s:
        raise ConfigurationError(f"Frozen K_s reconstruction failed for N_e={n_entities}")
    return reconstructed


def recompute_frozen_aggregates(values: np.ndarray, frozen: Mapping[str, Any]) -> dict[str, Any]:
    """Repeat the original Stage N R_null arithmetic without changing its order."""
    exact_mu_cond = float(frozen["exact_mu_cond"])
    deltas = values - exact_mu_cond
    mean_delta = float(deltas.mean())
    sd_delta = float(deltas.std(ddof=0))
    se_delta = sd_delta / math.sqrt(len(deltas))
    normal_lower = mean_delta - 1.96 * se_delta
    normal_upper = mean_delta + 1.96 * se_delta
    highres_lower = float(frozen["highres_interval_lower"])
    highres_upper = float(frozen["highres_interval_upper"])
    outside = (values < highres_lower) | (values > highres_upper)
    return {
        "mean_delta": mean_delta,
        "sd_delta": sd_delta,
        "SE_mean_delta": se_delta,
        "z_mean_delta": _finite_z(mean_delta, se_delta),
        "mean_delta_95_lower": normal_lower,
        "mean_delta_95_upper": normal_upper,
        "mean_delta_95_contains_zero": normal_lower <= 0.0 <= normal_upper,
        "observed_outside_highres_interval_count": int(outside.sum()),
        "observed_outside_highres_interval_rate": float(outside.mean()),
    }


def validate_replay(
    recomputed: Mapping[str, Any], frozen: Mapping[str, Any],
) -> dict[str, Any]:
    """Require exact integer/boolean equality and float equality within 1e-15."""
    comparisons: dict[str, Any] = {}
    maximum = 0.0
    for field in FROZEN_AGGREGATE_FIELDS:
        actual = recomputed[field]
        expected = frozen[field]
        if isinstance(expected, bool) or isinstance(expected, int):
            matches = type(actual) is type(expected) and actual == expected
            discrepancy: float | None = None
        else:
            discrepancy = abs(float(actual) - float(expected))
            maximum = max(maximum, discrepancy)
            matches = actual == expected or discrepancy <= REPLAY_TOLERANCE
        comparisons[field] = {
            "frozen": expected,
            "replayed": actual,
            "exactly_equal": actual == expected,
            "absolute_discrepancy": discrepancy,
            "accepted": matches,
        }
        if not matches:
            raise ConfigurationError(
                f"R_null replay mismatch for N_e={frozen['N_e']}, field={field}: "
                f"frozen={expected!r}, replayed={actual!r}"
            )
    return {
        "accepted": True,
        "tolerance": REPLAY_TOLERANCE,
        "maximum_numerical_discrepancy": maximum,
        "metrics": comparisons,
    }


def replay_all() -> tuple[dict[int, np.ndarray], dict[int, dict[str, Any]], dict[str, Any]]:
    """Replay only R_null and validate every stream before any artifact is written."""
    if _sha256(RESULTS_PATH) != FROZEN_RESULTS_SHA256:
        raise ConfigurationError("Frozen Stage N results hash differs from the finalized Stage N commit")
    config = load_stage_n_config()
    results = _load_json(RESULTS_PATH)
    fixtures = _fixture_map(results)
    recovered: dict[int, np.ndarray] = {}
    validations: dict[int, dict[str, Any]] = {}
    for n_entities in EXPECTED_GRID:
        frozen = fixtures[n_entities]
        if int(frozen["R_null"]) != 5000 or int(config["R_null"]) != 5000:
            raise ConfigurationError(f"Frozen R_null count changed for N_e={n_entities}")
        expected_seed = int(frozen["scientific_seeds"]["null_observed"])
        if expected_seed != int(config["null_observed_seeds"][str(n_entities)]):
            raise ConfigurationError(f"Frozen R_null seed changed for N_e={n_entities}")
        frame = reconstruct_frozen_fixture(frozen, config)
        simulation = simulate_conditional_values(frame, replicates=5000, rng_seed=expected_seed)
        expected_k_s = {str(key): int(value) for key, value in frozen["K_s"].items()}
        if simulation["K_s"] != expected_k_s:
            raise ConfigurationError(f"R_null replay K_s changed for N_e={n_entities}")
        values = simulation["values"]
        if len(values) != 5000:
            raise ConfigurationError(f"R_null replay count differs for N_e={n_entities}")
        recomputed = recompute_frozen_aggregates(values, frozen)
        validations[n_entities] = validate_replay(recomputed, frozen)
        recovered[n_entities] = values
    overall = {
        "all_six_replays_accepted": True,
        "tolerance": REPLAY_TOLERANCE,
        "maximum_numerical_discrepancy": max(
            validation["maximum_numerical_discrepancy"] for validation in validations.values()
        ),
        "per_fixture": {str(key): value for key, value in validations.items()},
    }
    return recovered, validations, overall


def _write_draw_file(path: Path, values: np.ndarray, exact_mu_cond: float) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("replicate_id", "P_obs", "delta_realized"), lineterminator="\n",
        )
        writer.writeheader()
        for index, value in enumerate(values, start=1):
            writer.writerow({
                "replicate_id": index,
                "P_obs": float(value),
                "delta_realized": float(value - exact_mu_cond),
            })


def _append_csv_fields(path: Path, additions: Mapping[int, Mapping[str, Any]], fields: tuple[str, ...]) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        original_fields = list(reader.fieldnames or ())
        rows = list(reader)
    final_fields = original_fields + [field for field in fields if field not in original_fields]
    for row in rows:
        values = additions[int(row["N_e"])]
        for field in fields:
            row[field] = values[field]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=final_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def persist_validated_replay(
    recovered: Mapping[int, np.ndarray], validations: Mapping[int, Mapping[str, Any]],
    overall: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist recovered draws and derived diagnostics after all six validations pass."""
    if not overall["all_six_replays_accepted"] or set(recovered) != set(EXPECTED_GRID):
        raise ConfigurationError("Cannot persist an incomplete or unvalidated R_null replay")
    frozen_results = _load_json(RESULTS_PATH)
    original_results = copy.deepcopy(frozen_results)
    fixtures = _fixture_map(frozen_results)
    DRAW_DIR.mkdir(parents=True, exist_ok=False)
    hashes: dict[str, str] = {}
    additions: dict[int, dict[str, Any]] = {}
    for n_entities in EXPECTED_GRID:
        frozen = fixtures[n_entities]
        values = recovered[n_entities]
        draw_path = DRAW_DIR / f"r_null_N{n_entities}.csv"
        _write_draw_file(draw_path, values, float(frozen["exact_mu_cond"]))
        draw_hash = _sha256(draw_path)
        hashes[str(n_entities)] = draw_hash
        production_lower = float(frozen["production_interval_lower"])
        production_upper = float(frozen["production_interval_upper"])
        production_outside = (values < production_lower) | (values > production_upper)
        lower_difference = 100.0 * (
            production_lower - float(frozen["highres_interval_lower"])
        )
        upper_difference = 100.0 * (
            production_upper - float(frozen["highres_interval_upper"])
        )
        width_difference = float(frozen["production_interval_width_pp"]) - float(
            frozen["highres_interval_width_pp"]
        )
        additions[n_entities] = {
            "persistence_grid_step": 1.0 / n_entities,
            "persistence_grid_step_pp": 100.0 / n_entities,
            "observed_outside_production_interval_count": int(production_outside.sum()),
            "observed_outside_production_interval_rate": float(production_outside.mean()),
            "production_minus_highres_lower_pp": lower_difference,
            "production_minus_highres_upper_pp": upper_difference,
            "production_minus_highres_width_pp": width_difference,
            "absolute_lower_endpoint_difference_pp": abs(lower_difference),
            "absolute_upper_endpoint_difference_pp": abs(upper_difference),
            "r_null_replay_validation_maximum_numerical_discrepancy": validations[n_entities][
                "maximum_numerical_discrepancy"
            ],
            "r_null_draws_path": str(draw_path.relative_to(RESULTS_PATH.parent.parent.parent.parent)),
            "r_null_draws_sha256": draw_hash,
        }
        frozen.update(additions[n_entities])
        frozen["persistence_grid_definition"] = (
            "P_obs is an integer repeat-entity count divided by N_e, so observed values lie on an "
            "arithmetic grid with spacing 1/N_e; not every grid point is claimed to be conditionally "
            "attainable under fixed K and K_s"
        )
        frozen["legacy_grid_step_aliases"] = {
            "attainable_step": "alias of persistence_grid_step retained for backward compatibility",
            "attainable_step_pp": "alias of persistence_grid_step_pp retained for backward compatibility",
        }
        frozen["production_interval_outside_rate_interpretation"] = (
            "proportion of independently null-generated observed allocations falling outside the "
            "corresponding descriptive permutation reference interval"
        )
    for original, updated in zip(original_results["fixtures"], frozen_results["fixtures"], strict=True):
        for key, value in original.items():
            if updated[key] != value:
                raise ConfigurationError(f"Original Stage N value changed for N_e={original['N_e']}: {key}")
    manifest = {
        "artifact_role": "deterministically_replayed_previously_unsaved_r_null_draws",
        "starting_commit": STARTING_COMMIT,
        "frozen_results_sha256_before_finalization": FROZEN_RESULTS_SHA256,
        "frozen_stage_n_config_sha256": _sha256(CONFIG_PATH),
        "replay_count_per_fixture": 5000,
        "all_six_frozen_aggregates_reproduced": True,
        "comparison_tolerance": REPLAY_TOLERANCE,
        "maximum_numerical_discrepancy": overall["maximum_numerical_discrepancy"],
        "files": {
            str(n_entities): {
                "path": additions[n_entities]["r_null_draws_path"],
                "sha256": hashes[str(n_entities)],
            }
            for n_entities in EXPECTED_GRID
        },
        "no_new_scientific_seed_or_realization_selected": True,
        "provenance_note": (
            "The original Stage N execution persisted aggregate R_null statistics but not individual "
            "P_obs values. These files materialize that deterministic stream using the frozen code path, "
            "fixtures, K_s values, and seeds, after reproducing every frozen aggregate metric."
        ),
        "per_fixture_validation": {str(key): value for key, value in validations.items()},
    }
    HASH_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    frozen_results["r_null_replay_finalization"] = {
        key: value for key, value in manifest.items() if key != "per_fixture_validation"
    }
    RESULTS_PATH.write_text(
        json.dumps(frozen_results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    summary_fields = FINALIZATION_FIELDS[:10]
    resolution_fields = (
        "persistence_grid_step", "persistence_grid_step_pp",
        "observed_outside_production_interval_count", "observed_outside_production_interval_rate",
        "production_minus_highres_lower_pp", "production_minus_highres_upper_pp",
        "production_minus_highres_width_pp", "absolute_lower_endpoint_difference_pp",
        "absolute_upper_endpoint_difference_pp",
    )
    _append_csv_fields(SUMMARY_PATH, additions, summary_fields)
    _append_csv_fields(RESOLUTION_PATH, additions, resolution_fields)
    return manifest


def verify_persisted_artifacts() -> dict[str, Any]:
    """Verify committed replay artifacts without initializing an RNG or replaying draws."""
    manifest = _load_json(HASH_MANIFEST_PATH)
    finalized = _fixture_map(_load_json(RESULTS_PATH))
    maximum = 0.0
    for n_entities in EXPECTED_GRID:
        record = manifest["files"][str(n_entities)]
        path = ROOT / record["path"]
        if _sha256(path) != record["sha256"]:
            raise ConfigurationError(f"Recovered draw hash mismatch for N_e={n_entities}")
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 5000 or [int(row["replicate_id"]) for row in rows] != list(range(1, 5001)):
            raise ConfigurationError(f"Recovered draw count or IDs differ for N_e={n_entities}")
        values = np.asarray([float(row["P_obs"]) for row in rows], dtype=float)
        frozen = _load_json(OUTPUT_DIR / "fixtures" / f"n_{n_entities}.json")
        validation = validate_replay(recompute_frozen_aggregates(values, frozen), frozen)
        maximum = max(maximum, validation["maximum_numerical_discrepancy"])
        production_outside = (
            (values < float(frozen["production_interval_lower"]))
            | (values > float(frozen["production_interval_upper"]))
        )
        current = finalized[n_entities]
        if current["observed_outside_production_interval_count"] != int(production_outside.sum()):
            raise ConfigurationError(f"Production outside count mismatch for N_e={n_entities}")
        if current["observed_outside_production_interval_rate"] != float(production_outside.mean()):
            raise ConfigurationError(f"Production outside rate mismatch for N_e={n_entities}")
    if maximum > REPLAY_TOLERANCE:
        raise ConfigurationError("Persisted replay exceeds the predeclared validation tolerance")
    return {
        "mode": "verify_existing_without_rng",
        "all_six_frozen_aggregates_reproduced": True,
        "maximum_numerical_discrepancy": maximum,
        "verified_draw_files": len(EXPECTED_GRID),
    }


def main() -> None:
    if HASH_MANIFEST_PATH.exists():
        print(json.dumps(verify_persisted_artifacts(), indent=2, sort_keys=True))
        return
    recovered, validations, overall = replay_all()
    manifest = persist_validated_replay(recovered, validations, overall)
    print(json.dumps({
        "all_six_frozen_aggregates_reproduced": manifest["all_six_frozen_aggregates_reproduced"],
        "maximum_numerical_discrepancy": manifest["maximum_numerical_discrepancy"],
        "recovered_draw_files": len(manifest["files"]),
        "sha256_manifest": str(HASH_MANIFEST_PATH),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
