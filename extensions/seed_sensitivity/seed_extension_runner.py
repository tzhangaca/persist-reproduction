"""Isolated production runner for the frozen twenty-seed FDH extension.

Phase 1C validates this program but does not call ``execute``. Existing four-
seed reconstruction artifacts are reused read-only; only the sixteen added
seeds per procedure are fit after a future explicit authorization.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import yaml


FROZEN_COMMIT = "775286696ce0523555a9c996d5f51843df78ff07"
FROZEN_TREE = "48a0555c674bbd7b55e6adc6e8e805e0febb4be8"
EXPECTED_INTERPRETER = "/opt/miniconda3/envs/fp_persistence/bin/python"
DATA_SHA256 = "4f04feb3195e896df50f5047020dfbc54592345ed3bf4f064f2e9d6ca2e6153e"
SEED_LIST_SHA256 = "32e6f1a70f2a31a08cdefd8b480ba2555749e39ca3bf5779c566220b640c2f47"
SEED_PROTOCOL_SHA256 = "3de6c8a09d72d0ef3b875f3ea8421b9fb15a4c1fa1c8ce168b8ab13c8a0c8aa6"
VALIDATED_WORKER_SHA256 = "62a9eb492379bbc0b40c61ba8cdc211412ea542eca041b998780c1a5f0cd77da"
RF101_HISTORICAL_HASH = "c38579a1d9e49236ca9f5314bf8b98a1c3cb2c204ed5a1cf1a0a784a821cb0b1"
RF101_RECONSTRUCTED_HASH = "ff2bc5a0d3ad6b50fbeb55a2be4cfc9eb5fae78e07d4a8d16831fb2473beeec0"
ORIGINAL_SEEDS = (20260916, 101, 202, 303)
FAMILIES = ("LogisticRegression", "RandomForest", "LGBM-Base")
REFERENCE_CALL_NAMES = (
    "primary_exposure_5_19",
    "sensitivity_exposure_2_4",
    "sensitivity_exposure_20_plus",
    "validation_frozen_threshold_exposure_5_19",
)


@dataclass(frozen=True)
class PlannedRun:
    family: str
    configuration: str
    seed: int
    action: str
    provenance_class: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=lambda item: item.item() if isinstance(item, np.generic) else str(item)) + "\n",
        encoding="utf-8",
    )


def git_value(repository: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repository, check=True, capture_output=True, text=True
    ).stdout.strip()


def load_seed_record(phase1b: Path) -> dict[str, Any]:
    path = phase1b / "FROZEN_SEED_LIST.json"
    if sha256_file(path) != SEED_LIST_SHA256:
        raise RuntimeError("frozen seed list hash mismatch")
    if sha256_file(phase1b / "SEED_STABILITY_PROTOCOL.md") != SEED_PROTOCOL_SHA256:
        raise RuntimeError("seed protocol hash mismatch")
    record = json.loads(path.read_text(encoding="utf-8"))
    seeds = record["all_20_seeds_in_execution_order"]
    if len(seeds) != 20 or len(set(seeds)) != 20 or tuple(seeds[:4]) != ORIGINAL_SEEDS:
        raise RuntimeError("invalid frozen twenty-seed record")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or not 0 < seed <= 2**32 - 1 for seed in seeds):
        raise RuntimeError("seed outside nonzero uint32 domain")
    return record


def validate_v4_configuration(path: Path) -> dict[str, Any]:
    if sha256_file(path) != "984072927319f510e358eb0fea66687014152bb0d32dcba06a1dc1c2aca22d5a":
        raise RuntimeError("v4 configuration hash mismatch")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = config["rq1_cross_family"]["models"]
    expected = {
        "LogisticRegression": {"penalty": "l2", "C": 1.0, "solver": "saga", "max_iter": 5000, "tol": 0.0001, "class_weight": None},
        "RandomForest": {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 5, "max_features": "sqrt", "bootstrap": True, "class_weight": None, "n_jobs": -1},
        "LGBM-Base": {"learning_rate": 0.07, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.90, "bagging_fraction": 0.85, "bagging_freq": 1},
    }
    for family, fields in expected.items():
        for key, value in fields.items():
            if models[family][key] != value:
                raise RuntimeError(f"frozen configuration mismatch: {family}.{key}")
    return config


def build_plan(seed_record: Mapping[str, Any]) -> tuple[PlannedRun, ...]:
    seeds = tuple(seed_record["all_20_seeds_in_execution_order"])
    return tuple(
        PlannedRun(
            family=family,
            configuration=family,
            seed=seed,
            action="reuse_verified_reconstruction" if seed in ORIGINAL_SEEDS else "fit_new_after_authorization",
            provenance_class=(
                "POST_CONFIRMATORY_RECONSTRUCTION_EVIDENCE"
                if seed in ORIGINAL_SEEDS
                else "POST_CONFIRMATORY_SEED_EXTENSION_NEW_RUN"
            ),
        )
        for family in FAMILIES
        for seed in seeds
    )


def verification_manifest(
    *,
    phase1b: Path,
    research_repo: Path,
    reconstructed_root: Path,
    validated_worker: Path,
) -> dict[str, Any]:
    record = load_seed_record(phase1b)
    config = validate_v4_configuration(research_repo / "configs/v4_cross_family.yaml")
    if git_value(research_repo, "rev-parse", f"{FROZEN_COMMIT}^{{commit}}") != FROZEN_COMMIT:
        raise RuntimeError("frozen commit is unavailable")
    if git_value(research_repo, "rev-parse", f"{FROZEN_COMMIT}^{{tree}}") != FROZEN_TREE:
        raise RuntimeError("frozen tree mismatch")
    if sha256_file(validated_worker) != VALIDATED_WORKER_SHA256:
        raise RuntimeError("validated reconstruction worker hash mismatch")
    required_existing = [
        reconstructed_root / "runs" / f"{family}__seed_{seed}"
        for family in FAMILIES for seed in ORIGINAL_SEEDS
    ]
    missing = [str(path) for path in required_existing if not path.is_dir()]
    if missing:
        raise RuntimeError(f"missing verified reconstruction run directories: {missing}")
    return {
        "schema": "persistence_seed_extension_execution_manifest_v1",
        "classification": "POST_CONFIRMATORY_DESIGN_VALIDATION_NO_NEW_MODELS_TRAINED",
        "verified_utc": utc_now(),
        "frozen_commit": FROZEN_COMMIT,
        "frozen_tree": FROZEN_TREE,
        "phase1b_seed_list_sha256": SEED_LIST_SHA256,
        "phase1b_seed_protocol_sha256": SEED_PROTOCOL_SHA256,
        "validated_worker_sha256": VALIDATED_WORKER_SHA256,
        "v4_config_sha256": sha256_file(research_repo / "configs/v4_cross_family.yaml"),
        "implementation_manifest_sha256": sha256_file(research_repo / "configs/implementation_manifest.yaml"),
        "runtime_lock_sha256": sha256_file(research_repo / "configs/runtime_lock.json"),
        "frozen_features": {"numeric": ["TX_AMOUNT"], "categorical": ["event_hour", "event_day_of_week", "event_month"]},
        "temporal_design": {"training": "2018-04-01/2018-07-30", "validation": "2018-07-31/2018-08-30", "audit": "2018-08-31/2018-09-30"},
        "operating_point": {"legitimate_budget_k": 5895, "tie_break": "score_descending_event_id_ascending"},
        "primary_exposure": [5, 19],
        "permutation": {"replicates": 2000, "seed": 2026091601},
        "run_count": 60,
        "reused_run_count": 12,
        "new_run_count_after_future_authorization": 48,
        "runs": [asdict(item) for item in build_plan(record)],
        "rf101_alert_hash_warning": {
            "status": "UNRESOLVED_HISTORICAL_ARTIFACT_DISCREPANCY",
            "historical_ordered_alert_hash": RF101_HISTORICAL_HASH,
            "reconstructed_ordered_alert_hash": RF101_RECONSTRUCTED_HASH,
            "scientific_aggregate_fields_match": True,
            "restriction": "reconstructed membership must not be represented as original September event-level evidence",
        },
        "v4_configuration_loaded_and_validated": bool(config),
    }


def write_checksums(directory: Path) -> None:
    records = []
    for path in sorted(item for item in directory.rglob("*") if item.is_file() and item.name != "SHA256SUMS.json"):
        records.append({"path": str(path.relative_to(directory)), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    write_json(directory / "SHA256SUMS.json", records)


def runtime_versions() -> dict[str, str]:
    import lightgbm
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lightgbm": lightgbm.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "PyYAML": yaml.__version__,
    }


def preprocessing_manifest(fitted: Any) -> dict[str, Any]:
    preprocessor = fitted.preprocessor
    output: dict[str, Any] = {
        "class": type(preprocessor).__name__,
        "numeric_features": list(preprocessor.numeric_features),
        "categorical_features": list(preprocessor.categorical_features),
        "categorical_vocabularies": {
            key: list(value) for key, value in getattr(preprocessor, "vocabularies", {}).items()
        },
    }
    imputer = getattr(preprocessor, "numeric_imputer", None)
    scaler = getattr(preprocessor, "numeric_scaler", None)
    if imputer is not None and hasattr(imputer, "statistics_"):
        output["numeric_imputer_statistics"] = np.asarray(imputer.statistics_, dtype=float).tolist()
    if scaler is not None and hasattr(scaler, "mean_"):
        output["numeric_scaler_mean"] = np.asarray(scaler.mean_, dtype=float).tolist()
        output["numeric_scaler_scale"] = np.asarray(scaler.scale_, dtype=float).tolist()
    return output


def serialize_run_artifacts(
    directory: Path,
    *,
    event_ids: Sequence[Any],
    scores: Sequence[float],
    validation_event_ids: Sequence[Any] | None,
    validation_scores: Sequence[float] | None,
    selected_event_ids: Sequence[Any],
    context_assignments: pd.DataFrame,
    entity_outcomes: pd.DataFrame,
    stratum_counts: pd.DataFrame,
    reference_draws: Mapping[str, Sequence[float]],
    model_metadata: Mapping[str, Any],
    result: Mapping[str, Any],
    provenance: Mapping[str, Any],
    model_object: Any | None = None,
) -> None:
    """Atomic serializer shared by synthetic validation and authorized runs."""
    if directory.exists():
        raise FileExistsError(directory)
    incomplete = directory.with_name(f".{directory.name}.incomplete")
    if incomplete.exists():
        raise FileExistsError(incomplete)
    incomplete.mkdir(parents=True)
    ids = np.asarray(event_ids)
    score_array = np.asarray(scores, dtype=np.float64)
    if ids.ndim != 1 or score_array.shape != ids.shape or not np.isfinite(score_array).all():
        raise ValueError("event IDs and finite scores must be aligned vectors")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("event IDs must be unique")
    selected = tuple(selected_event_ids)
    if not set(selected).issubset(set(ids.tolist())) or len(selected) != len(set(selected)):
        raise ValueError("selected event IDs must be unique members of the score vector")
    np.savez_compressed(incomplete / "audit_scores.npz", event_id=ids, score=score_array)
    if validation_event_ids is not None or validation_scores is not None:
        validation_ids = np.asarray(validation_event_ids)
        validation_score_array = np.asarray(validation_scores, dtype=np.float64)
        if validation_ids.ndim != 1 or validation_score_array.shape != validation_ids.shape or not np.isfinite(validation_score_array).all():
            raise ValueError("validation event IDs and scores must be aligned finite vectors")
        np.savez_compressed(
            incomplete / "validation_scores.npz",
            event_id=validation_ids,
            score=validation_score_array,
        )
    pd.DataFrame({"selection_rank": np.arange(1, len(selected) + 1), "event_id": selected}).to_csv(
        incomplete / "selected_false_positive_event_ids.csv", index=False, lineterminator="\n"
    )
    context_assignments.to_csv(incomplete / "resolved_context_assignments.csv", index=False, lineterminator="\n")
    entity_outcomes.to_csv(incomplete / "primary_entity_outcomes.csv", index=False, lineterminator="\n")
    stratum_counts.to_csv(incomplete / "stratum_counts.csv", index=False, lineterminator="\n")
    for name, values in reference_draws.items():
        pd.DataFrame({
            "replicate": np.arange(1, len(values) + 1),
            "repeat_fp_proportion": values,
        }).to_csv(
            incomplete / f"permutation_{name}.csv",
            index=False,
            lineterminator="\n",
        )
    if model_object is not None:
        joblib.dump(model_object, incomplete / "fitted_model_and_preprocessor.joblib", compress=3)
    write_json(incomplete / "model_metadata.json", model_metadata)
    write_json(incomplete / "run_result.json", result)
    write_json(incomplete / "execution_provenance.json", provenance)
    write_json(incomplete / "artifact_identity_manifest.json", {
        "audit_scores_file_sha256": sha256_file(incomplete / "audit_scores.npz"),
        "validation_scores_file_sha256": (
            sha256_file(incomplete / "validation_scores.npz")
            if (incomplete / "validation_scores.npz").exists() else None
        ),
        "selected_event_ids_file_sha256": sha256_file(incomplete / "selected_false_positive_event_ids.csv"),
        "selection_order": "score_descending_then_event_id_ascending",
        "selected_event_count": len(selected),
        "selected_event_ids_ordered_sha256": hashlib.sha256(
            "\n".join(map(str, selected)).encode("utf-8")
        ).hexdigest(),
        "context_assignments_file_sha256": sha256_file(incomplete / "resolved_context_assignments.csv"),
        "entity_outcomes_file_sha256": sha256_file(incomplete / "primary_entity_outcomes.csv"),
        "stratum_counts_file_sha256": sha256_file(incomplete / "stratum_counts.csv"),
    })
    write_checksums(incomplete)
    incomplete.rename(directory)


def synthetic_dry_run(output: Path) -> dict[str, Any]:
    frame = pd.DataFrame({
        "TRANSACTION_ID": np.arange(12, dtype=np.int64),
        "CUSTOMER_ID": np.repeat(np.arange(4), 3),
        "TX_DATETIME": pd.date_range("2018-09-01", periods=12, freq="h"),
        "TX_AMOUNT": np.linspace(10, 120, 12),
        "TX_FRAUD": [0, 0, 1] * 4,
        "event_hour": np.arange(12) % 24,
        "event_day_of_week": 5,
        "event_month": 9,
    })
    scores = np.linspace(0.01, 0.99, len(frame))
    selected = frame.nlargest(2, "TRANSACTION_ID")["TRANSACTION_ID"].tolist()
    context = pd.DataFrame({"event_id": frame["TRANSACTION_ID"], "entity_id": frame["CUSTOMER_ID"], "final_stratum_id": ["s1"] * 6 + ["s2"] * 6})
    entities = pd.DataFrame({"entity_id": np.arange(4), "legitimate_exposure": [2] * 4, "false_positive_count": [0, 0, 1, 1], "repeat_fp": False, "eligible": False})
    strata = pd.DataFrame({"final_stratum_id": ["s1", "s2"], "M_s": [6, 6], "K_s": [0, 2]})
    run_dir = output / "synthetic_run"
    serialize_run_artifacts(
        run_dir,
        event_ids=frame["TRANSACTION_ID"],
        scores=scores,
        validation_event_ids=None,
        validation_scores=None,
        selected_event_ids=selected,
        context_assignments=context,
        entity_outcomes=entities,
        stratum_counts=strata,
        reference_draws={"primary_exposure_5_19": [0.0] * 20},
        model_metadata={"family": "SyntheticSchemaOnly", "seed": 3886000116, "trained": False},
        result={"status": "NOT_ESTIMABLE", "reason": "zero_eligible_entities", "scientific_result": None},
        provenance={"classification": "SYNTHETIC_RUNNER_SCHEMA_DRY_RUN", "frozen_training_invoked": False},
    )
    files = sorted(str(path.relative_to(run_dir)) for path in run_dir.iterdir() if path.is_file())
    return {"status": "PASS", "production_schema_columns": list(frame.columns), "artifact_files": files}


def _load_worker(path: Path):
    if sha256_file(path) != VALIDATED_WORKER_SHA256:
        raise RuntimeError("validated worker hash mismatch")
    spec = importlib.util.spec_from_file_location("validated_artifact_worker", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load validated worker")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execute_new_runs(args: argparse.Namespace, manifest_record: Mapping[str, Any]) -> None:
    """Fit only the 48 added-seed instances after future explicit approval.

    The implementation deliberately delegates frozen data loading, temporal and
    context construction, model fitting, scoring, evaluation, and artifact
    capture to the already validated reconstruction worker. Phase 1C never
    calls this function. A future authorized execution must provide an exact
    frozen-source checkout and the literal authorization token.
    """
    if args.authorization_token != "AUTHORIZED_AFTER_PHASE1C_REVIEW":
        raise RuntimeError("full seed extension is not authorized")
    if sys.executable != EXPECTED_INTERPRETER:
        raise RuntimeError(f"wrong interpreter: {sys.executable}")
    if git_value(args.frozen_source, "rev-parse", "HEAD") != FROZEN_COMMIT or git_value(args.frozen_source, "rev-parse", "HEAD^{tree}") != FROZEN_TREE:
        raise RuntimeError("frozen source checkout mismatch")
    if sha256_file(args.data) != DATA_SHA256:
        raise RuntimeError("FDH data hash mismatch")
    if args.output.exists():
        raise FileExistsError(args.output)
    worker = _load_worker(args.validated_worker)
    sys.path.insert(0, str(args.frozen_source / "src"))
    from fp_persistence.confirmation import ExecutionControls, load_environment_data
    from fp_persistence.config import load_manifest
    import fp_persistence.confirmation as confirmation
    from fp_persistence.features import ELIGIBLE_FEATURES
    from fp_persistence.model_registry import (
        LGBM_BASE_PARAMS, LOGISTIC_PARAMS, RANDOM_FOREST_PARAMS, ModelRunSpec,
        fit_binary_model,
    )
    frozen_manifest = load_manifest(args.frozen_source / "configs/implementation_manifest.yaml")
    frame = load_environment_data("fraud_detection_handbook", [args.data], frozen_manifest)
    args.output.mkdir(parents=True)
    (args.output / "runs").mkdir()
    write_json(args.output / "VERIFIED_EXECUTION_MANIFEST.json", manifest_record)
    training, validation, audit, fields, context, _ = worker.save_common_structure(
        args.output, frame=frame, manifest=frozen_manifest
    )
    controls = ExecutionControls(2000, 2026091601, 2000, 2026091602, False)
    params = {"LogisticRegression": LOGISTIC_PARAMS, "RandomForest": RANDOM_FOREST_PARAMS, "LGBM-Base": LGBM_BASE_PARAMS}
    new_runs = [item for item in manifest_record["runs"] if item["action"] == "fit_new_after_authorization"]
    summaries: list[dict[str, Any]] = []
    policy = ELIGIBLE_FEATURES["fraud_detection_handbook"]
    for planned in new_runs:
        family = planned["family"]
        seed = int(planned["seed"])
        name = f"{family}__seed_{seed}"
        run_dir = args.output / "runs" / name
        started = utc_now()
        start_clock = time.perf_counter()
        try:
            spec = ModelRunSpec(
                family, family, seed, dict(params[family], random_state=seed)
            )
            fitted = fit_binary_model(
                spec,
                training,
                training[fields.label],
                validation,
                validation[fields.label],
                numeric_features=policy["numeric"],
                categorical_features=policy["categorical"],
            )
            validation_scores = fitted.predict_scores(validation)
            audit_scores = fitted.predict_scores(audit)
            references: dict[str, Any] = {}
            call_state = {"index": -1, "name": None}
            original_population = confirmation._persistence_for_population
            original_reference = confirmation.simulate_context_reference

            def population_wrapper(*call_args: Any, **call_kwargs: Any) -> Any:
                call_state["index"] += 1
                if call_state["index"] >= len(REFERENCE_CALL_NAMES):
                    raise RuntimeError("unexpected persistence-population call")
                call_state["name"] = REFERENCE_CALL_NAMES[call_state["index"]]
                return original_population(*call_args, **call_kwargs)

            def reference_wrapper(*call_args: Any, **call_kwargs: Any) -> Any:
                reference_name = call_state["name"]
                if reference_name is None or reference_name in references:
                    raise RuntimeError("ambiguous reference-capture state")
                value = original_reference(*call_args, **call_kwargs)
                references[str(reference_name)] = value
                return value

            confirmation._persistence_for_population = population_wrapper
            confirmation.simulate_context_reference = reference_wrapper
            try:
                output, entity_frame, selected_ids = confirmation.evaluate_model_scores(
                    environment="fraud_detection_handbook",
                    audit=audit,
                    validation=validation,
                    audit_scores=audit_scores,
                    validation_scores=validation_scores,
                    training=training,
                    fields=fields,
                    manifest=frozen_manifest,
                    controls=controls,
                )
            finally:
                confirmation._persistence_for_population = original_population
                confirmation.simulate_context_reference = original_reference
            if tuple(references) != REFERENCE_CALL_NAMES:
                raise RuntimeError("reference capture sequence mismatch")
            legitimate = audit.loc[audit[fields.label].eq(0), [fields.entity, fields.event_id]].copy()
            legitimate["false_positive"] = legitimate[fields.event_id].isin(set(selected_ids)).astype("int8")
            legitimate = legitimate.join(context[["final_stratum_id"]])
            stratum = legitimate.groupby("final_stratum_id", sort=True).agg(
                M_s=(fields.event_id, "size"), K_s=("false_positive", "sum")
            ).reset_index()
            context_artifact = pd.DataFrame({
                "event_id": legitimate[fields.event_id],
                "entity_id": legitimate[fields.entity],
                "final_stratum_id": legitimate["final_stratum_id"],
            })
            completed = utc_now()
            serialize_run_artifacts(
                run_dir,
                event_ids=audit[fields.event_id],
                scores=audit_scores,
                validation_event_ids=validation[fields.event_id],
                validation_scores=validation_scores,
                selected_event_ids=selected_ids,
                context_assignments=context_artifact,
                entity_outcomes=entity_frame,
                stratum_counts=stratum,
                reference_draws={key: value.replicates for key, value in references.items()},
                model_metadata={
                    "family": family,
                    "configuration": family,
                    "seed": seed,
                    "parameters": dict(spec.parameters),
                    "active_features": list(fitted.preprocessor.numeric_features + fitted.preprocessor.categorical_features),
                    "best_iteration": getattr(fitted.estimator, "best_iteration_", None),
                    "n_iter": getattr(fitted.estimator, "n_iter_", None),
                    "preprocessing_manifest": preprocessing_manifest(fitted),
                },
                result={"family": family, "seed": seed, **output},
                provenance={
                    "classification": "POST_CONFIRMATORY_SEED_EXTENSION_NEW_RUN",
                    "frozen_commit": FROZEN_COMMIT,
                    "frozen_tree": FROZEN_TREE,
                    "input_data_sha256": DATA_SHA256,
                    "started_utc": started,
                    "completed_utc": completed,
                    "elapsed_seconds": time.perf_counter() - start_clock,
                    "interpreter": sys.executable,
                    "platform": platform.platform(),
                    "runtime_versions": runtime_versions(),
                    "command": list(sys.argv),
                    "exit_status": "COMPLETE",
                    "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                    "permutation_replicates": 2000,
                    "permutation_seed": 2026091601,
                    "selected_event_count": len(selected_ids),
                    "selected_event_hash": output["alert_set_sha256"],
                    "historical_comparison": "NOT_APPLICABLE_NEW_SEED",
                },
                model_object=fitted,
            )
            summaries.append({"family": family, "seed": seed, "status": "COMPLETE", "run_directory": str(run_dir)})
        except Exception as error:
            failed = args.output / "runs" / f".{name}.failed"
            failed.mkdir(parents=True, exist_ok=False)
            write_json(failed / "execution_error.json", {
                "family": family,
                "seed": seed,
                "status": "FAILED_INCOMPLETE_NO_SCIENTIFIC_RESULT",
                "error_type": type(error).__name__,
                "error": str(error),
                "started_utc": started,
                "failed_utc": utc_now(),
            })
            summaries.append({"family": family, "seed": seed, "status": "FAILED_INCOMPLETE", "error_directory": str(failed)})
    write_json(args.output / "seed_extension_summary.json", {
        "classification": "POST_CONFIRMATORY_SEED_EXTENSION",
        "planned_new_runs": len(new_runs),
        "completed_new_runs": sum(item["status"] == "COMPLETE" for item in summaries),
        "failed_new_runs": sum(item["status"] != "COMPLETE" for item in summaries),
        "no_seed_replacement": True,
        "no_adaptive_stopping": True,
        "reused_original_runs": [item for item in manifest_record["runs"] if item["action"] == "reuse_verified_reconstruction"],
        "runs": summaries,
        "rf101_warning_preserved": manifest_record["rf101_alert_hash_warning"],
    })
    write_checksums(args.output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("validate", "synthetic-dry-run", "execute"))
    parser.add_argument("--phase1b", type=Path, required=True)
    parser.add_argument("--research-repo", type=Path, required=True)
    parser.add_argument("--reconstructed-root", type=Path, required=True)
    parser.add_argument("--validated-worker", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frozen-source", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--authorization-token")
    args = parser.parse_args()
    manifest = verification_manifest(
        phase1b=args.phase1b,
        research_repo=args.research_repo,
        reconstructed_root=args.reconstructed_root,
        validated_worker=args.validated_worker,
    )
    if args.mode == "validate":
        print(json.dumps(manifest, indent=2, sort_keys=True))
    elif args.mode == "synthetic-dry-run":
        if args.output is None or args.output.exists():
            raise RuntimeError("synthetic output must be a new directory")
        args.output.mkdir(parents=True)
        write_json(args.output / "VERIFIED_EXECUTION_MANIFEST.json", manifest)
        dry = synthetic_dry_run(args.output)
        write_json(args.output / "SYNTHETIC_DRY_RUN.json", dry)
        write_checksums(args.output)
        print(json.dumps(dry, indent=2, sort_keys=True))
    else:
        if args.output is None or args.frozen_source is None or args.data is None:
            raise RuntimeError("execute requires output, frozen-source, and data")
        execute_new_runs(args, manifest)


if __name__ == "__main__":
    main()
