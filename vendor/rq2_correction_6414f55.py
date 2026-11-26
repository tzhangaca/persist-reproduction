"""Auditable fixed-null correction for the frozen RQ2 paired estimand."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from .config import ConfigurationError, load_manifest
from .equivalence import generate_rq2_comparison_pairs


FROZEN_SCIENTIFIC_BASELINE_COMMIT = "775286696ce0523555a9c996d5f51843df78ff07"
CORRECTION_SCHEMA = "rq2_fixed_model_level_null_constant_translation_v1"
CORRECTION_METHOD = "constant_translation_of_legacy_observed_proportion_bootstrap"
FIXED_NULL_CONDITION = (
    "Each model-level context-conditioned null expectation is held fixed across "
    "the paired entity bootstrap replicates."
)
NOT_ESTIMABLE = "NOT_ESTIMABLE"
POINT_CROSSCHECK_ABS_TOLERANCE_PP = 1e-12


def sha256_file(path: Path) -> str:
    """Return a streaming SHA256 for one regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_result_bundle(directory: Path) -> dict[str, str]:
    """Hash every regular, non-symlink file in a source result bundle."""
    if not directory.is_dir():
        raise ConfigurationError(f"Source result directory does not exist: {directory}")
    hashes: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ConfigurationError(f"Source result bundle may not contain symlinks: {path}")
        if path.is_file():
            hashes[path.relative_to(directory).as_posix()] = sha256_file(path)
    if not hashes:
        raise ConfigurationError("Source result bundle contains no files")
    return hashes


def assess_equivalence(interval: Sequence[float], margin: float) -> bool:
    """Apply the frozen strict-inside equivalence condition."""
    if len(interval) != 2:
        raise ConfigurationError("An equivalence interval must contain exactly two endpoints")
    low, high = (_finite_number(value, "interval endpoint") for value in interval)
    frozen_margin = _finite_number(margin, "equivalence margin")
    if frozen_margin <= 0 or low > high:
        raise ConfigurationError("Equivalence margins must be positive and interval endpoints ordered")
    return low > -frozen_margin and high < frozen_margin


def translate_interval(interval: Sequence[float], shift_pp: float) -> tuple[float, float]:
    """Translate both percentile-interval endpoints by the fixed null shift."""
    if len(interval) != 2:
        raise ConfigurationError("A bootstrap interval must contain exactly two endpoints")
    low, high = (_finite_number(value, "bootstrap interval endpoint") for value in interval)
    shift = _finite_number(shift_pp, "constant shift")
    if low > high:
        raise ConfigurationError("Bootstrap interval endpoints must be ordered")
    return low + shift, high + shift


def translate_replicate_differences(
    differences: Sequence[float], shift_pp: float,
) -> tuple[float, ...]:
    """Translate synthetic replicate differences for deterministic validation."""
    shift = _finite_number(shift_pp, "constant shift")
    return tuple(_finite_number(value, "bootstrap replicate difference") + shift for value in differences)


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigurationError(f"{label} must be finite")
    return number


def _model_key(value: Mapping[str, Any], label: str) -> tuple[str, int]:
    configuration = value.get("configuration")
    seed = value.get("seed")
    if not isinstance(configuration, str) or isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigurationError(f"{label} requires a string configuration and integer seed")
    return configuration, seed


def _expected_comparisons() -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "comparison_type": comparison.comparison_type,
            "left": {
                "configuration": comparison.left.configuration,
                "seed": comparison.left.seed,
            },
            "right": {
                "configuration": comparison.right.configuration,
                "seed": comparison.right.seed,
            },
        }
        for comparison in generate_rq2_comparison_pairs()
    )


def _require_frozen_controls(manifest: Mapping[str, Any]) -> tuple[float, tuple[float, ...]]:
    try:
        equivalence = manifest["equivalence"]
        bootstrap = manifest["bootstrap"]
        primary_margin = _finite_number(equivalence["primary_margin_pp"], "primary margin")
        sensitivity_margins = tuple(
            _finite_number(value, "sensitivity margin")
            for value in equivalence["sensitivity_margins_pp"]
        )
    except (KeyError, TypeError) as error:
        raise ConfigurationError("Frozen equivalence controls are absent") from error
    if primary_margin != 0.82 or sensitivity_margins != (0.5, 0.75, 1.0):
        raise ConfigurationError("RQ2 correction requires the frozen equivalence margins")
    if equivalence.get("ci_level") != 0.90:
        raise ConfigurationError("RQ2 correction requires the frozen 90% interval")
    if bootstrap != {
        "replicates": 2000,
        "rng_seed": 2026091602,
        "resampling_unit": "entity",
        "pairing": "paired",
    }:
        raise ConfigurationError("RQ2 correction requires the frozen paired bootstrap controls")
    return primary_margin, sensitivity_margins


def _model_results(results: Mapping[str, Any]) -> dict[tuple[str, int], Mapping[str, Any]]:
    try:
        runs = results["rq2"]["model_runs"]
    except (KeyError, TypeError) as error:
        raise ConfigurationError("Source results do not contain RQ2 model runs") from error
    if not isinstance(runs, list):
        raise ConfigurationError("RQ2 model runs must be a list")
    mapped: dict[tuple[str, int], Mapping[str, Any]] = {}
    for run in runs:
        if not isinstance(run, Mapping):
            raise ConfigurationError("Every RQ2 model run must be a mapping")
        key = _model_key(run, "RQ2 model run")
        if key in mapped:
            raise ConfigurationError(f"Duplicate RQ2 model run: {key}")
        primary = run.get("primary_rq1")
        if not isinstance(primary, Mapping):
            raise ConfigurationError(f"RQ2 model run lacks primary_rq1: {key}")
        mapped[key] = primary
    expected_keys = {
        (configuration, seed)
        for configuration in ("LGBM-Base", "LGBM-Small", "LGBM-Large")
        for seed in (20260916, 101, 202, 303)
    }
    if set(mapped) != expected_keys:
        raise ConfigurationError("Source results do not contain exactly the frozen 12 RQ2 model runs")
    return mapped


def _not_estimable_correction(
    legacy: Mapping[str, Any], sensitivity_margins: Sequence[float],
) -> dict[str, Any]:
    if legacy.get("status") != NOT_ESTIMABLE:
        raise ConfigurationError("A non-estimable model pair must retain the legacy NOT_ESTIMABLE status")
    reason = legacy.get("reason")
    if not isinstance(reason, str) or not reason:
        raise ConfigurationError("A non-estimable comparison requires an explicit reason")
    for field in (
        "paired_difference_percentage_points",
        "unadjusted_90_percent_ci",
        "equivalent_at_primary_margin_0_82_pp",
    ):
        if legacy.get(field) is not None:
            raise ConfigurationError(f"Non-estimable legacy field must be null: {field}")
    return {
        "status": NOT_ESTIMABLE,
        "reason": reason,
        "left_null_expected_repeat_fp_proportion": None,
        "right_null_expected_repeat_fp_proportion": None,
        "constant_shift_percentage_points": None,
        "paired_excess_persistence_difference_percentage_points": None,
        "unadjusted_90_percent_paired_entity_bootstrap_ci": None,
        "equivalent_at_primary_margin_0_82_pp": None,
        "sensitivity_margin_assessments": {str(margin): None for margin in sensitivity_margins},
    }


def _correct_estimable_comparison(
    legacy: Mapping[str, Any],
    left_primary: Mapping[str, Any],
    right_primary: Mapping[str, Any],
    *,
    primary_margin: float,
    sensitivity_margins: Sequence[float],
) -> tuple[dict[str, Any], float, float]:
    if legacy.get("status") == NOT_ESTIMABLE:
        raise ConfigurationError("An estimable model pair cannot have a legacy NOT_ESTIMABLE status")
    left_observed = _finite_number(
        left_primary.get("observed_repeat_fp_proportion"), "left observed persistence",
    )
    right_observed = _finite_number(
        right_primary.get("observed_repeat_fp_proportion"), "right observed persistence",
    )
    left_null = _finite_number(
        left_primary.get("null_expected_repeat_fp_proportion"), "left null expectation",
    )
    right_null = _finite_number(
        right_primary.get("null_expected_repeat_fp_proportion"), "right null expectation",
    )
    left_excess = _finite_number(
        left_primary.get("excess_repeat_fp_percentage_points"), "left excess persistence",
    )
    right_excess = _finite_number(
        right_primary.get("excess_repeat_fp_percentage_points"), "right excess persistence",
    )
    legacy_difference = _finite_number(
        legacy.get("paired_difference_percentage_points"), "legacy paired difference",
    )
    expected_legacy = (left_observed - right_observed) * 100.0
    legacy_error = abs(legacy_difference - expected_legacy)
    if legacy_error > POINT_CROSSCHECK_ABS_TOLERANCE_PP:
        raise ConfigurationError("Legacy paired difference does not match the model-level observed proportions")

    legacy_interval = legacy.get("unadjusted_90_percent_ci")
    if not isinstance(legacy_interval, Sequence) or isinstance(legacy_interval, (str, bytes)):
        raise ConfigurationError("Legacy paired bootstrap interval is absent")
    shift_pp = (right_null - left_null) * 100.0
    corrected_interval = translate_interval(legacy_interval, shift_pp)
    corrected_direct = left_excess - right_excess
    corrected_translated = legacy_difference + shift_pp
    correction_error = abs(corrected_direct - corrected_translated)
    if correction_error > POINT_CROSSCHECK_ABS_TOLERANCE_PP:
        raise ConfigurationError("Translated difference does not match the independent model-level excess difference")

    corrected = {
        "left_null_expected_repeat_fp_proportion": left_null,
        "right_null_expected_repeat_fp_proportion": right_null,
        "constant_shift_percentage_points": shift_pp,
        "paired_excess_persistence_difference_percentage_points": corrected_direct,
        "translated_legacy_point_estimate_percentage_points": corrected_translated,
        "point_estimate_crosscheck_absolute_error_percentage_points": correction_error,
        "unadjusted_90_percent_paired_entity_bootstrap_ci": list(corrected_interval),
        "equivalent_at_primary_margin_0_82_pp": assess_equivalence(corrected_interval, primary_margin),
        "sensitivity_margin_assessments": {
            str(margin): assess_equivalence(corrected_interval, margin)
            for margin in sensitivity_margins
        },
        "false_interpretation": "criterion_not_met_not_evidence_of_non_equivalence",
    }
    return corrected, legacy_error, correction_error


def build_correction_payload(
    results: Mapping[str, Any], manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the corrected RQ2 companion payload without mutating source results."""
    primary_margin, sensitivity_margins = _require_frozen_controls(manifest)
    models = _model_results(results)
    try:
        legacy_comparisons = results["rq2"]["comparisons"]
    except (KeyError, TypeError) as error:
        raise ConfigurationError("Source results do not contain RQ2 comparisons") from error
    if not isinstance(legacy_comparisons, list):
        raise ConfigurationError("RQ2 comparisons must be a list")
    expected = _expected_comparisons()
    if len(legacy_comparisons) != len(expected):
        raise ConfigurationError("Source results must contain exactly 30 RQ2 comparisons")

    corrected_comparisons: list[dict[str, Any]] = []
    maximum_legacy_error = 0.0
    maximum_correction_error = 0.0
    not_estimable_count = 0
    for index, (legacy, expected_pair) in enumerate(zip(legacy_comparisons, expected), start=1):
        if not isinstance(legacy, Mapping):
            raise ConfigurationError(f"RQ2 comparison {index} must be a mapping")
        for field in ("comparison_type", "left", "right"):
            if legacy.get(field) != expected_pair[field]:
                raise ConfigurationError(f"RQ2 comparison order or identity mismatch at position {index}")
        left_key = _model_key(legacy["left"], f"comparison {index} left model")
        right_key = _model_key(legacy["right"], f"comparison {index} right model")
        left_primary, right_primary = models[left_key], models[right_key]
        pair_not_estimable = (
            left_primary.get("status") == NOT_ESTIMABLE
            or right_primary.get("status") == NOT_ESTIMABLE
        )
        if pair_not_estimable:
            correction = _not_estimable_correction(legacy, sensitivity_margins)
            not_estimable_count += 1
        else:
            correction, legacy_error, correction_error = _correct_estimable_comparison(
                legacy,
                left_primary,
                right_primary,
                primary_margin=primary_margin,
                sensitivity_margins=sensitivity_margins,
            )
            maximum_legacy_error = max(maximum_legacy_error, legacy_error)
            maximum_correction_error = max(maximum_correction_error, correction_error)
        corrected_comparisons.append({
            "comparison_index": index,
            "comparison_type": legacy["comparison_type"],
            "left": deepcopy(legacy["left"]),
            "right": deepcopy(legacy["right"]),
            "legacy_observed_proportion_implementation": deepcopy(dict(legacy)),
            "fixed_null_excess_persistence_correction": correction,
        })

    payload = {
        "schema": CORRECTION_SCHEMA,
        "scientific_estimand": "paired_difference_in_5_19_absolute_excess_persistence_percentage_points",
        "correction_method": CORRECTION_METHOD,
        "conditioning_assumption": FIXED_NULL_CONDITION,
        "legacy_implementation": (
            "paired entity bootstrap of observed repeat-FP proportions; retained verbatim for audit"
        ),
        "primary_margin_percentage_points": primary_margin,
        "sensitivity_margins_percentage_points": list(sensitivity_margins),
        "comparison_count": len(corrected_comparisons),
        "comparisons": corrected_comparisons,
        "interpretation_guardrail": (
            "A false equivalence assessment means the strict equivalence criterion was not met; "
            "it is not evidence that the models are non-equivalent."
        ),
    }
    validation = {
        "status": "PASS",
        "checks": {
            "frozen_30_pair_identity_and_order": "PASS",
            "frozen_margins_and_bootstrap_controls": "PASS",
            "legacy_observed_difference_crosschecks": "PASS",
            "independent_model_level_excess_difference_crosschecks": "PASS",
            "not_estimable_state_preserved": "PASS",
        },
        "estimable_comparison_count": len(corrected_comparisons) - not_estimable_count,
        "not_estimable_comparison_count": not_estimable_count,
        "maximum_legacy_point_crosscheck_absolute_error_pp": maximum_legacy_error,
        "maximum_corrected_point_crosscheck_absolute_error_pp": maximum_correction_error,
        "point_crosscheck_absolute_tolerance_pp": POINT_CROSSCHECK_ABS_TOLERANCE_PP,
    }
    return payload, validation


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"Cannot read JSON source artifact: {path}") from error
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"JSON artifact must contain a mapping: {path}")
    return value


def _json_text(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _git_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _git_worktree_clean(root: Path) -> bool:
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True,
    ).stdout
    return not status.strip()


def write_correction_bundle(
    *,
    source_result_dir: Path,
    output_dir: Path,
    repository_root: Path,
    require_clean_implementation: bool = True,
) -> dict[str, Any]:
    """Read one immutable legacy result bundle and atomically write its correction companion."""
    source = source_result_dir.resolve()
    output = output_dir.resolve()
    root = repository_root.resolve()
    if output == source or output.is_relative_to(source):
        raise ConfigurationError("Correction output must not be the source directory or a child of it")
    if output.exists():
        raise ConfigurationError(f"Refusing to overwrite correction output: {output}")
    implementation_clean = _git_worktree_clean(root)
    if require_clean_implementation and not implementation_clean:
        raise ConfigurationError("Implementation-correction worktree must be clean before use")

    before_hashes = hash_result_bundle(source)
    results_path = source / "results.json"
    provenance_path = source / "provenance.json"
    if "results.json" not in before_hashes or "provenance.json" not in before_hashes:
        raise ConfigurationError("Source bundle requires results.json and provenance.json")
    execution_log = source / "execution.log"
    if "execution.log" not in before_hashes or "status=complete" not in execution_log.read_text(encoding="utf-8").splitlines():
        raise ConfigurationError("Source result bundle is not marked complete")
    results = _read_json(results_path)
    source_provenance = _read_json(provenance_path)
    source_commit = source_provenance.get("git_commit")
    if source_commit != FROZEN_SCIENTIFIC_BASELINE_COMMIT:
        raise ConfigurationError(
            "Source result provenance does not match the frozen scientific baseline commit"
        )
    manifest_path = root / "configs" / "implementation_manifest.yaml"
    manifest = load_manifest(manifest_path)
    correction, validation = build_correction_payload(results, manifest)
    after_hashes = hash_result_bundle(source)
    if after_hashes != before_hashes:
        raise ConfigurationError("Source result bundle changed while the correction was being built")

    correction_commit = _git_commit(root)
    timestamp = datetime.now(timezone.utc).isoformat()
    source_hash_record = {
        "source_result_directory": str(source),
        "hash_algorithm": "SHA256",
        "files": before_hashes,
        "verified_unchanged_before_and_after_read": True,
    }
    correction_provenance = {
        "timestamp_utc": timestamp,
        "scientific_baseline_commit": FROZEN_SCIENTIFIC_BASELINE_COMMIT,
        "source_result_git_commit": source_commit,
        "implementation_correction_git_commit": correction_commit,
        "implementation_correction_worktree_clean": implementation_clean,
        "source_results_json_sha256": before_hashes["results.json"],
        "source_provenance_json_sha256": before_hashes["provenance.json"],
        "implementation_manifest_sha256": sha256_file(manifest_path),
        "correction_schema": CORRECTION_SCHEMA,
        "correction_method": CORRECTION_METHOD,
        "conditioning_assumption": FIXED_NULL_CONDITION,
        "source_bundle_modified": False,
        "scientific_parameters_changed": False,
        "unchanged_scientific_controls": [
            "primary equivalence margin +/-0.82 percentage points",
            "30 frozen RQ2 comparisons and ordering",
            "four frozen model seeds",
            "entity definitions",
            "exact 2% legitimate false-positive budget",
            "context-conditioned permutation reference",
            "2000 paired entity bootstrap replicates and seed 2026091602",
        ],
    }
    validation_record = {
        **validation,
        "timestamp_utc": timestamp,
        "source_bundle_hashes_unchanged": True,
        "correction_output_is_companion_not_replacement": True,
        "legacy_fields_retained_verbatim": True,
        "full_models_or_resampling_executed": False,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.staging-", dir=output.parent) as staging_name:
        staging = Path(staging_name)
        (staging / "rq2_excess_correction.json").write_text(
            _json_text(correction), encoding="utf-8",
        )
        (staging / "correction_provenance.json").write_text(
            _json_text(correction_provenance), encoding="utf-8",
        )
        (staging / "source_file_hashes.json").write_text(
            _json_text(source_hash_record), encoding="utf-8",
        )
        (staging / "validation_record.json").write_text(
            _json_text(validation_record), encoding="utf-8",
        )
        (staging / "execution.log").write_text(
            f"completed_utc={timestamp}\nstatus=complete\noperation=rq2_implementation_correction\n",
            encoding="utf-8",
        )
        if output.exists():
            raise ConfigurationError(f"Refusing to overwrite correction output: {output}")
        os.rename(staging, output)
    return {
        "output_dir": str(output),
        "correction_commit": correction_commit,
        "comparison_count": correction["comparison_count"],
        "validation_status": validation_record["status"],
    }
