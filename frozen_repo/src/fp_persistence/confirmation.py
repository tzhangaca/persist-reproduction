"""Deterministic v4 confirmation orchestration; real execution is manifest-gated."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .bootstrap import paired_entity_bootstrap_difference
from .config import ConfigurationError
from .datasets.base import validate_required_core_fields
from .datasets.ibm import assign_ibm_source_row_id, ibm_mcc_as_categorical, parse_ibm_core
from .datasets.sparkov import combine_sparkov_sources
from .diagnostics import compute_alert_churn, compute_alert_set_overlap
from .equivalence import generate_rq2_comparison_pairs
from .execution_audit import EXPECTED_INTERPRETER, EXPECTED_RUNTIME, sha256_file, verify_runtime
from .feature_stability import assign_rq3_feature_groups, compute_training_feature_stability
from .features import ELIGIBLE_FEATURES, canonicalize_us_zip, derive_common_temporal_features, derive_sparkov_age_years
from .model_registry import (
    LGBM_EARLY_STOPPING_ROUNDS,
    LGBM_BASE_PARAMS,
    V4_MODEL_SEEDS,
    ModelRunSpec,
    build_lgbm_rq2_registry,
    build_rq1_model_registry,
    classify_cross_family_outcome,
    fit_binary_model,
    summarize_family_persistence,
)
from .null_reference import (
    apply_amount_bins,
    build_context_strata,
    fit_training_amount_bins,
    harmonized_no_coarse_context_hierarchy,
    primary_context_hierarchy,
    simulate_context_reference,
)
from .operating_point import exact_budget_k, select_exact_legitimate_fraction
from .persistence import compute_persistence_summary, compute_repeat_fp_by_entity
from .temporal import make_temporal_split
from .validation import FROZEN_HASH, validate_manifest

NOT_ESTIMABLE = "NOT_ESTIMABLE"
ZERO_ELIGIBLE_ENTITIES = "zero_eligible_entities"
FAMILY_CLASSIFICATION_NOT_APPLICABLE = (
    "FAMILY CLASSIFICATION NOT APPLICABLE — PRIMARY ESTIMAND NOT ESTIMABLE"
)
CROSS_FAMILY_INTERPRETATION_NOT_APPLICABLE = (
    "CROSS-FAMILY PRIMARY RQ1 INTERPRETATION NOT APPLICABLE — "
    "PRIMARY ESTIMAND NOT ESTIMABLE IN THIS ENVIRONMENT"
)


@dataclass(frozen=True)
class ExecutionControls:
    permutation_replicates: int
    permutation_seed: int
    bootstrap_replicates: int
    bootstrap_seed: int
    synthetic_fixture: bool = False


@dataclass(frozen=True)
class EnvironmentFields:
    entity: str
    timestamp: str
    label: str
    amount: str
    event_id: str
    coarse_context: str | None


def _is_not_estimable(result: Mapping[str, Any]) -> bool:
    return result.get("status") == NOT_ESTIMABLE


def _shared_not_estimable_reason(results: Sequence[Mapping[str, Any]]) -> str:
    reasons = {result.get("reason") for result in results if _is_not_estimable(result)}
    if len(reasons) != 1 or None in reasons:
        raise ConfigurationError("Non-estimable results require one explicit shared reason")
    return str(next(iter(reasons)))


def _not_estimable_family_summary(
    family: str, seed_results: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    primary_results = [seed_results[seed] for seed in V4_MODEL_SEEDS]
    reason = _shared_not_estimable_reason(primary_results)
    return {
        "family": family,
        "seed_estimates": tuple(
            (seed, None if _is_not_estimable(seed_results[seed]) else seed_results[seed]["excess_repeat_fp_percentage_points"])
            for seed in V4_MODEL_SEEDS
        ),
        "median": None,
        "minimum": None,
        "maximum": None,
        "classification": FAMILY_CLASSIFICATION_NOT_APPLICABLE,
        "status": NOT_ESTIMABLE,
        "reason": reason,
    }


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def canonical_binary_label(values: pd.Series, *, environment: str) -> pd.Series:
    """Strictly canonicalize each authoritative binary outcome field."""
    if environment == "ibm":
        stripped = values.astype("string").str.strip()
        mapping = {"No": 0, "Yes": 1}
        if stripped.isna().any() or not set(stripped.unique()).issubset(mapping):
            raise ConfigurationError("IBM outcome must contain only authoritative Yes/No values")
        return stripped.map(mapping).astype("int8")
    numeric = pd.to_numeric(values, errors="raise")
    if numeric.isna().any() or not set(numeric.astype(int).unique()).issubset({0, 1}) or not np.equal(numeric, numeric.astype(int)).all():
        raise ConfigurationError(f"{environment} outcome must be binary 0/1")
    return numeric.astype("int8")


def load_environment_data(environment: str, paths: Sequence[Path], manifest: Mapping[str, Any]) -> pd.DataFrame:
    """Load and canonicalize one environment after outcome access is authorized."""
    dataset = manifest["datasets"][environment]
    if environment == "sparkov":
        if len(paths) != 2:
            raise ConfigurationError("Sparkov execution requires fraudTrain.csv and fraudTest.csv")
        expected = {item["name"]: item["sha256"] for item in dataset["source_artifacts"]}
        for path in paths:
            if expected.get(path.name) != sha256_file(path):
                raise ConfigurationError(f"Sparkov input hash mismatch: {path.name}")
        frames = []
        for path in paths:
            frame = pd.read_csv(path)
            unnamed = [column for column in frame if str(column).startswith("Unnamed:")]
            frame = frame.drop(columns=unnamed)
            frames.append(frame)
        frame = combine_sparkov_sources(frames)
        frame["is_fraud"] = canonical_binary_label(frame["is_fraud"], environment=environment)
        frame["age_years"] = derive_sparkov_age_years(frame["dob"], frame["trans_date_trans_time"])
        frame = pd.concat([frame, derive_common_temporal_features(frame["trans_date_trans_time"])], axis=1)
        frame["zip"] = canonicalize_us_zip(frame["zip"])
        return frame
    if environment == "ibm":
        if len(paths) != 1:
            raise ConfigurationError("IBM execution requires the extracted card_transaction.v1.csv")
        expected = dataset["source_artifacts"]["extracted_csv"]["sha256"]
        if sha256_file(paths[0]) != expected:
            raise ConfigurationError("IBM extracted CSV hash mismatch")
        raw = assign_ibm_source_row_id(pd.read_csv(paths[0]))
        frame = parse_ibm_core(raw)
        frame["Is Fraud?"] = canonical_binary_label(frame["Is Fraud?"], environment=environment)
        frame = pd.concat([frame, derive_common_temporal_features(frame["__event_timestamp"])], axis=1)
        frame["Zip"] = canonicalize_us_zip(frame["Zip"])
        frame["MCC"] = ibm_mcc_as_categorical(frame["MCC"])
        return frame.sort_values(["__event_timestamp", "__source_row_id"], kind="mergesort").reset_index(drop=True)
    if environment == "fraud_detection_handbook":
        if len(paths) != 1:
            raise ConfigurationError("FDH execution requires the immutable generated CSV")
        if sha256_file(paths[0]) != dataset["generator"]["generated_data_hash"]:
            raise ConfigurationError("FDH generated artifact hash mismatch")
        frame = pd.read_csv(paths[0])
        required = ["CUSTOMER_ID", "TX_DATETIME", "TX_FRAUD", "TX_AMOUNT", "TRANSACTION_ID"]
        validate_required_core_fields(frame, required_fields=required, transaction_id_field="TRANSACTION_ID")
        frame["TX_DATETIME"] = pd.to_datetime(frame["TX_DATETIME"], format="%Y-%m-%d %H:%M:%S", errors="raise")
        frame["TX_AMOUNT"] = pd.to_numeric(frame["TX_AMOUNT"], errors="raise")
        frame["TX_FRAUD"] = canonical_binary_label(frame["TX_FRAUD"], environment=environment)
        frame = pd.concat([frame, derive_common_temporal_features(frame["TX_DATETIME"])], axis=1)
        return frame.sort_values(["TX_DATETIME", "TRANSACTION_ID"], kind="mergesort").reset_index(drop=True)
    raise ConfigurationError(f"Unknown confirmation environment: {environment}")


def resolve_fields(environment: str, manifest: Mapping[str, Any]) -> EnvironmentFields:
    dataset = manifest["datasets"][environment]
    coarse = dataset["coarse_context"]["field"] if dataset["coarse_context"]["status"] == "AVAILABLE" else None
    return EnvironmentFields(
        dataset["entity_id_field"], dataset["timestamp_field"], dataset["label_field"],
        dataset["amount_field"], dataset["transaction_id_field"], coarse,
    )


def _context_frame(
    legitimate_audit: pd.DataFrame,
    *,
    fields: EnvironmentFields,
    amount_bins: Any,
    include_coarse: bool,
    minimum_stratum_size: int,
) -> pd.DataFrame:
    timestamps = pd.to_datetime(legitimate_audit[fields.timestamp], errors="raise")
    context = pd.DataFrame(index=legitimate_audit.index)
    context["calendar_day"] = timestamps.dt.strftime("%Y-%m-%d")
    context["six_hour_block"] = (timestamps.dt.hour // 6).astype("int8")
    context["amount_bin"] = apply_amount_bins(legitimate_audit[fields.amount], amount_bins)
    if include_coarse:
        if fields.coarse_context is None:
            raise ConfigurationError("Coarse-context null requested where no field is frozen")
        context["coarse_context"] = legitimate_audit[fields.coarse_context].astype("string").fillna("__MISSING__")
    hierarchy = primary_context_hierarchy("sparkov" if include_coarse else "fraud_detection_handbook")
    resolved = build_context_strata(context, hierarchy=hierarchy, minimum_stratum_size=minimum_stratum_size)
    return context.join(resolved)


def _persistence_for_population(
    legitimate_audit: pd.DataFrame,
    *,
    fields: EnvironmentFields,
    selected_ids: Sequence[Any],
    context: pd.DataFrame,
    entity_column: str,
    exposure_min: int,
    exposure_max: int | None,
    controls: ExecutionControls,
) -> tuple[dict[str, Any], pd.DataFrame]:
    transaction = legitimate_audit[[entity_column, fields.event_id]].copy()
    transaction["legitimate"] = True
    transaction["false_positive"] = transaction[fields.event_id].isin(set(selected_ids)).astype("int8")
    transaction = transaction.join(context[["final_stratum_id"]])
    entities = compute_repeat_fp_by_entity(
        transaction,
        entity_column=entity_column,
        legitimate_column="legitimate",
        false_positive_column="false_positive",
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        minimum_false_positives=2,
    )
    observed = compute_persistence_summary(entities)

    if observed.denominator == 0:
        return {
            "population": {"exposure_min": exposure_min, "exposure_max": exposure_max},
            "status": NOT_ESTIMABLE,
            "reason": ZERO_ELIGIBLE_ENTITIES,
            "observed_repeat_fp_proportion": None,
            "null_expected_repeat_fp_proportion": None,
            "excess_repeat_fp_percentage_points": None,
            "observed_expected_ratio": None,
            "excess_repeated_fp_entity_count": None,
            "null_interval_95": None,
            "eligible_entity_count": 0,
            "repeated_fp_entity_count": 0,
        }, entities

    def statistic(candidate: pd.DataFrame) -> float:
        candidate_entities = compute_repeat_fp_by_entity(
            candidate,
            entity_column=entity_column,
            legitimate_column="legitimate",
            false_positive_column="false_positive",
            exposure_min=exposure_min,
            exposure_max=exposure_max,
            minimum_false_positives=2,
        )
        return compute_persistence_summary(candidate_entities).proportion

    reference = simulate_context_reference(
        transaction,
        stratum_column="final_stratum_id",
        false_positive_column="false_positive",
        statistic=statistic,
        replicates=controls.permutation_replicates,
        rng_seed=controls.permutation_seed,
    )
    excess_pp = (observed.proportion - reference.expectation) * 100
    ratio = observed.proportion / reference.expectation if reference.expectation > 0 else (
        float("inf") if observed.proportion > 0 else float("nan")
    )
    result = {
        "population": {"exposure_min": exposure_min, "exposure_max": exposure_max},
        "observed_repeat_fp_proportion": observed.proportion,
        "null_expected_repeat_fp_proportion": reference.expectation,
        "excess_repeat_fp_percentage_points": excess_pp,
        "observed_expected_ratio": ratio,
        "excess_repeated_fp_entity_count": observed.numerator - reference.expectation * observed.denominator,
        "null_interval_95": reference.interval_95,
        "eligible_entity_count": observed.denominator,
        "repeated_fp_entity_count": observed.numerator,
    }
    return result, entities


def evaluate_model_scores(
    *,
    environment: str,
    audit: pd.DataFrame,
    validation: pd.DataFrame,
    audit_scores: np.ndarray,
    validation_scores: np.ndarray,
    training: pd.DataFrame,
    fields: EnvironmentFields,
    manifest: Mapping[str, Any],
    controls: ExecutionControls,
) -> tuple[dict[str, Any], pd.DataFrame, tuple[Any, ...]]:
    if len(audit_scores) != len(audit) or len(validation_scores) != len(validation):
        raise ConfigurationError("Score vectors must align with their partitions")
    audit_work = audit.copy()
    audit_work["__score"] = audit_scores
    audit_work["__legitimate"] = audit_work[fields.label].eq(0)
    selection = select_exact_legitimate_fraction(
        audit_work,
        score_column="__score",
        legitimate_column="__legitimate",
        transaction_id_column=fields.event_id,
        operating_point_config=manifest["operating_point"]["primary"],
    )
    legitimate_audit = audit_work.loc[audit_work["__legitimate"]].copy()
    training_legitimate = training.loc[training[fields.label].eq(0)]
    amount_bins = fit_training_amount_bins(training_legitimate[fields.amount])
    primary_context = _context_frame(
        legitimate_audit,
        fields=fields,
        amount_bins=amount_bins,
        include_coarse=fields.coarse_context is not None,
        minimum_stratum_size=manifest["null_reference"]["minimum_stratum_size"],
    )
    population = manifest["population"]
    primary, entity_frame = _persistence_for_population(
        legitimate_audit,
        fields=fields,
        selected_ids=selection.transaction_ids,
        context=primary_context,
        entity_column=fields.entity,
        exposure_min=population["primary_legitimate_exposure_min"],
        exposure_max=population["primary_legitimate_exposure_max"],
        controls=controls,
    )
    sensitivities: dict[str, Any] = {}
    for low, high in population["sensitivity_strata"]:
        result, _ = _persistence_for_population(
            legitimate_audit,
            fields=fields,
            selected_ids=selection.transaction_ids,
            context=primary_context,
            entity_column=fields.entity,
            exposure_min=low,
            exposure_max=high,
            controls=controls,
        )
        sensitivities[f"exposure_{low}_{'plus' if high is None else high}"] = result
    if environment in {"sparkov", "ibm"}:
        no_coarse_context = _context_frame(
            legitimate_audit,
            fields=fields,
            amount_bins=amount_bins,
            include_coarse=False,
            minimum_stratum_size=manifest["null_reference"]["minimum_stratum_size"],
        )
        harmonized, _ = _persistence_for_population(
            legitimate_audit,
            fields=fields,
            selected_ids=selection.transaction_ids,
            context=no_coarse_context,
            entity_column=fields.entity,
            exposure_min=population["primary_legitimate_exposure_min"],
            exposure_max=population["primary_legitimate_exposure_max"],
            controls=controls,
        )
        sensitivities["harmonized_no_coarse"] = harmonized
    if environment == "ibm":
        user_only, _ = _persistence_for_population(
            legitimate_audit,
            fields=fields,
            selected_ids=selection.transaction_ids,
            context=primary_context,
            entity_column="User",
            exposure_min=population["primary_legitimate_exposure_min"],
            exposure_max=population["primary_legitimate_exposure_max"],
            controls=controls,
        )
        sensitivities["ibm_user_only_entity"] = user_only

    validation_work = validation.copy()
    validation_work["__score"] = validation_scores
    validation_legitimate = validation_work.loc[validation_work[fields.label].eq(0)]
    validation_k = exact_budget_k(len(validation_legitimate), manifest["operating_point"]["primary"])
    validation_ranked = validation_legitimate.sort_values(
        ["__score", fields.event_id], ascending=[False, True], kind="mergesort",
    )
    threshold = float("inf") if validation_k == 0 else float(validation_ranked.iloc[validation_k - 1]["__score"])
    validation_selected = tuple(
        legitimate_audit.loc[legitimate_audit["__score"] >= threshold, fields.event_id].tolist()
    )
    validation_sensitivity, _ = _persistence_for_population(
        legitimate_audit,
        fields=fields,
        selected_ids=validation_selected,
        context=primary_context,
        entity_column=fields.entity,
        exposure_min=population["primary_legitimate_exposure_min"],
        exposure_max=population["primary_legitimate_exposure_max"],
        controls=controls,
    )
    sensitivities["validation_frozen_threshold"] = {
        **validation_sensitivity,
        "validation_threshold": threshold,
        "interpretation": "deployment_oriented_sensitivity_not_primary_cross_model_comparison",
    }
    labels = audit_work[fields.label].to_numpy(dtype=int)
    if len(set(labels)) != 2:
        raise ConfigurationError("Audit discrimination metrics require both outcome classes")
    selected_scores = legitimate_audit.loc[
        legitimate_audit[fields.event_id].isin(selection.transaction_ids), "__score"
    ]
    threshold_score = float(selected_scores.min()) if len(selected_scores) else float("nan")
    full_percentile = float((audit_scores <= threshold_score).mean()) if len(selected_scores) else float("nan")
    fraud_scores = audit_work.loc[audit_work[fields.label].eq(1), "__score"]
    fraud_percentile = float((fraud_scores <= threshold_score).mean()) if len(selected_scores) and len(fraud_scores) else float("nan")
    legitimate_scores = legitimate_audit["__score"]
    quantiles = legitimate_scores.quantile([0.975, 0.98, 0.985])
    diagnostics = {
        "raw_score_threshold": threshold_score,
        "threshold_percentile_full_audit": full_percentile,
        "threshold_percentile_fraud_scores": fraud_percentile,
        "legitimate_score_q97_5": float(quantiles.loc[0.975]),
        "legitimate_score_q98_0": float(quantiles.loc[0.98]),
        "legitimate_score_q98_5": float(quantiles.loc[0.985]),
        "legitimate_q98_5_minus_q97_5": float(quantiles.loc[0.985] - quantiles.loc[0.975]),
        "legitimate_tied_at_threshold": int((legitimate_scores == threshold_score).sum()),
    }
    result = {
        "metrics": {
            "pr_auc": float(average_precision_score(labels, audit_scores)),
            "roc_auc": float(roc_auc_score(labels, audit_scores)),
        },
        "exact_budget": {"k": selection.k, "fraction": 0.02, "tie_break": fields.event_id},
        "primary_rq1": primary,
        "sensitivities": sensitivities,
        "score_tail_diagnostics": diagnostics,
        "alert_set_sha256": hashlib.sha256(
            "\n".join(map(str, selection.transaction_ids)).encode("utf-8")
        ).hexdigest(),
    }
    return result, entity_frame, selection.transaction_ids


def run_confirmation_frame(
    frame: pd.DataFrame,
    *,
    environment: str,
    manifest: Mapping[str, Any],
    controls: ExecutionControls,
) -> dict[str, Any]:
    """Run frozen RQ1/RQ2/RQ3 on a canonical frame.

    Non-production control counts are accepted only for explicitly marked
    synthetic fixtures; real execution must use the manifest counts and seeds.
    """
    frozen_controls = ExecutionControls(
        manifest["null_reference"]["permutation_replicates"],
        manifest["null_reference"]["rng_seed"],
        manifest["bootstrap"]["replicates"],
        manifest["bootstrap"]["rng_seed"],
        False,
    )
    if not controls.synthetic_fixture and controls != frozen_controls:
        raise ConfigurationError("Real confirmation controls must exactly match the frozen manifest")
    fields = resolve_fields(environment, manifest)
    split = make_temporal_split(
        frame[fields.timestamp],
        audit_days=manifest["temporal_design"]["audit_days"],
        validation_days=manifest["temporal_design"]["validation_days"],
    )
    training, validation, audit = frame.loc[split.training].copy(), frame.loc[split.validation].copy(), frame.loc[split.audit].copy()
    if training.empty or validation.empty or audit.empty:
        raise ConfigurationError("Temporal split must have nonempty training, validation, and audit partitions")
    policy = ELIGIBLE_FEATURES[environment]
    numeric, categorical = policy["numeric"], policy["categorical"]
    model_outputs: dict[tuple[str, int], dict[str, Any]] = {}
    entity_frames: dict[tuple[str, int], pd.DataFrame] = {}
    alert_sets: dict[tuple[str, int], tuple[Any, ...]] = {}
    fitted_models: list[dict[str, Any]] = []

    registry = list(build_rq1_model_registry())
    registry.extend(spec for spec in build_lgbm_rq2_registry() if spec.configuration != "LGBM-Base")
    for spec in registry:
        fitted = fit_binary_model(
            spec,
            training,
            training[fields.label],
            validation,
            validation[fields.label],
            numeric_features=numeric,
            categorical_features=categorical,
        )
        output, entity_frame, alerts = evaluate_model_scores(
            environment=environment,
            audit=audit,
            validation=validation,
            audit_scores=fitted.predict_scores(audit),
            validation_scores=fitted.predict_scores(validation),
            training=training,
            fields=fields,
            manifest=manifest,
            controls=controls,
        )
        key = (spec.configuration, spec.seed)
        model_outputs[key] = output
        entity_frames[key] = entity_frame
        alert_sets[key] = alerts
        fitted_models.append({
            "family": spec.family,
            "configuration": spec.configuration,
            "seed": spec.seed,
            "parameters": dict(spec.parameters),
            "estimator_parameters": fitted.estimator.get_params(),
            "validation_only_early_stopping_rounds": (
                LGBM_EARLY_STOPPING_ROUNDS if spec.family in {"LGBM-Base", "LightGBM"} else None
            ),
            "active_features": list(fitted.preprocessor.numeric_features + fitted.preprocessor.categorical_features),
        })

    cross_family_runs = [
        {
            "family": spec.family,
            "seed": spec.seed,
            **model_outputs[(spec.configuration, spec.seed)],
        }
        for spec in build_rq1_model_registry()
    ]
    family_summary_objects = []
    family_summaries: list[dict[str, Any]] = []
    cross_family_not_estimable = False
    for family in ("LogisticRegression", "RandomForest", "LGBM-Base"):
        seed_results = {
            seed: model_outputs[(family, seed)]["primary_rq1"]
            for seed in V4_MODEL_SEEDS
        }
        if any(_is_not_estimable(result) for result in seed_results.values()):
            family_summaries.append(_not_estimable_family_summary(family, seed_results))
            cross_family_not_estimable = True
        else:
            estimates = {
                seed: seed_results[seed]["excess_repeat_fp_percentage_points"]
                for seed in V4_MODEL_SEEDS
            }
            summary = summarize_family_persistence(family, estimates)
            family_summary_objects.append(summary)
            family_summaries.append(asdict(summary))

    rq2_model_runs = [
        {
            "configuration": configuration,
            "seed": seed,
            **model_outputs[(configuration, seed)],
        }
        for configuration in ("LGBM-Base", "LGBM-Small", "LGBM-Large")
        for seed in V4_MODEL_SEEDS
    ]
    rq2_seed_summaries = {}
    for configuration in ("LGBM-Base", "LGBM-Small", "LGBM-Large"):
        primary_results = [
            model_outputs[(configuration, seed)]["primary_rq1"]
            for seed in V4_MODEL_SEEDS
        ]
        if any(_is_not_estimable(result) for result in primary_results):
            rq2_seed_summaries[configuration] = {
                "individual_seed_estimates": {
                    str(seed): None if _is_not_estimable(result) else result["excess_repeat_fp_percentage_points"]
                    for seed, result in zip(V4_MODEL_SEEDS, primary_results)
                },
                "mean": None,
                "sd": None,
                "range": None,
                "status": NOT_ESTIMABLE,
                "reason": _shared_not_estimable_reason(primary_results),
            }
        else:
            values = [result["excess_repeat_fp_percentage_points"] for result in primary_results]
            rq2_seed_summaries[configuration] = {
                "individual_seed_estimates": dict(zip(map(str, V4_MODEL_SEEDS), values)),
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "range": [float(min(values)), float(max(values))],
            }
    rq2_results = []
    for comparison in generate_rq2_comparison_pairs():
        left_key = (comparison.left.configuration, comparison.left.seed)
        right_key = (comparison.right.configuration, comparison.right.seed)
        left_primary = model_outputs[left_key]["primary_rq1"]
        right_primary = model_outputs[right_key]["primary_rq1"]

        if _is_not_estimable(left_primary) or _is_not_estimable(right_primary):
            rq2_results.append({
                "comparison_type": comparison.comparison_type,
                "left": asdict(comparison.left),
                "right": asdict(comparison.right),
                "paired_difference_percentage_points": None,
                "unadjusted_90_percent_ci": None,
                "equivalent_at_primary_margin_0_82_pp": None,
                "sensitivity_margin_assessments": {
                    str(margin): None for margin in manifest["equivalence"]["sensitivity_margins_pp"]
                },
                "alert_set_jaccard": compute_alert_set_overlap(alert_sets[left_key], alert_sets[right_key]),
                "alert_churn": compute_alert_churn(alert_sets[left_key], alert_sets[right_key]),
                "status": NOT_ESTIMABLE,
                "reason": _shared_not_estimable_reason([left_primary, right_primary]),
                "left_eligible_entity_count": left_primary["eligible_entity_count"],
                "right_eligible_entity_count": right_primary["eligible_entity_count"],
            })
            continue

        def statistic(entity_frame: pd.DataFrame) -> float:
            return compute_persistence_summary(entity_frame).proportion * 100

        bootstrap = paired_entity_bootstrap_difference(
            entity_frames[left_key],
            entity_frames[right_key],
            entity_column=fields.entity,
            statistic=statistic,
            replicates=controls.bootstrap_replicates,
            rng_seed=controls.bootstrap_seed,
            ci_level=manifest["equivalence"]["ci_level"],
        )
        low, high = bootstrap.interval
        primary_margin = manifest["equivalence"]["primary_margin_pp"]
        sensitivities = {
            str(margin): low > -margin and high < margin
            for margin in manifest["equivalence"]["sensitivity_margins_pp"]
        }
        rq2_results.append({
            "comparison_type": comparison.comparison_type,
            "left": asdict(comparison.left),
            "right": asdict(comparison.right),
            "paired_difference_percentage_points": bootstrap.estimate,
            "unadjusted_90_percent_ci": bootstrap.interval,
            "equivalent_at_primary_margin_0_82_pp": low > -primary_margin and high < primary_margin,
            "sensitivity_margin_assessments": sensitivities,
            "alert_set_jaccard": compute_alert_set_overlap(alert_sets[left_key], alert_sets[right_key]),
            "alert_churn": compute_alert_churn(alert_sets[left_key], alert_sets[right_key]),
        })

    stability = compute_training_feature_stability(
        training,
        entity_column=fields.entity,
        numeric_features=numeric,
        categorical_features=categorical,
        minimum_transactions=manifest["rq3"]["stability"]["minimum_training_transactions_per_entity"],
    )
    valid_scores = {item.feature: item.stability_score for item in stability if item.stability_score is not None}
    groups = assign_rq3_feature_groups(valid_scores)
    rq3_runs: list[dict[str, Any]] = []
    if groups.estimable:
        for group_name, features in (
            ("Stable-Group", groups.relatively_entity_stable),
            ("Varying-Group", groups.transaction_varying),
        ):
            group_numeric = tuple(feature for feature in numeric if feature in features)
            group_categorical = tuple(feature for feature in categorical if feature in features)
            for seed in V4_MODEL_SEEDS:
                spec = ModelRunSpec("LightGBM", group_name, seed, dict(LGBM_BASE_PARAMS, random_state=seed))
                fitted = fit_binary_model(
                    spec,
                    training,
                    training[fields.label],
                    validation,
                    validation[fields.label],
                    numeric_features=group_numeric,
                    categorical_features=group_categorical,
                )
                output, _, _ = evaluate_model_scores(
                    environment=environment,
                    audit=audit,
                    validation=validation,
                    audit_scores=fitted.predict_scores(audit),
                    validation_scores=fitted.predict_scores(validation),
                    training=training,
                    fields=fields,
                    manifest=manifest,
                    controls=controls,
                )
                rq3_runs.append({"model": group_name, "seed": seed, "features": list(features), **output})
                fitted_models.append({
                    "family": "LightGBM", "configuration": group_name, "seed": seed,
                    "parameters": dict(spec.parameters),
                    "estimator_parameters": fitted.estimator.get_params(),
                    "validation_only_early_stopping_rounds": LGBM_EARLY_STOPPING_ROUNDS,
                    "active_features": list(features),
                })
    rq3_seed_summary: dict[str, Any] = {}
    for group_name in ("Stable-Group", "Varying-Group"):
        group_runs = [
            run
            for run in rq3_runs if run["model"] == group_name
        ]
        if group_runs:
            primary_results = [run["primary_rq1"] for run in group_runs]
            if any(_is_not_estimable(result) for result in primary_results):
                rq3_seed_summary[group_name] = {
                    "mean": None,
                    "sd": None,
                    "range": None,
                    "status": NOT_ESTIMABLE,
                    "reason": _shared_not_estimable_reason(primary_results),
                }
            else:
                values = [result["excess_repeat_fp_percentage_points"] for result in primary_results]
                rq3_seed_summary[group_name] = {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "range": [float(min(values)), float(max(values))],
                }
    dates = pd.to_datetime(audit[fields.timestamp])
    return {
        "environment": environment,
        "audit_period": {"start": dates.min().date().isoformat(), "end": dates.max().date().isoformat()},
        "primary_population": {
            "legitimate_exposure_min": manifest["population"]["primary_legitimate_exposure_min"],
            "legitimate_exposure_max": manifest["population"]["primary_legitimate_exposure_max"],
        },
        "rq1_cross_family": {
            "runs": cross_family_runs,
            "family_summaries": family_summaries,
            "prespecified_interpretation_case": (
                CROSS_FAMILY_INTERPRETATION_NOT_APPLICABLE
                if cross_family_not_estimable
                else classify_cross_family_outcome(family_summary_objects)
            ),
            "formal_hypothesis_test": False,
        },
        "rq2": {
            "model_runs": rq2_model_runs,
            "seed_stability_summaries": rq2_seed_summaries,
            "pair_count": len(rq2_results),
            "comparisons": rq2_results,
        },
        "rq3": {
            "stability_table": [asdict(item) for item in stability],
            "groups": asdict(groups),
            "full_base_runs": [
                {"model": "Full LGBM-Base", "seed": seed, **model_outputs[("LGBM-Base", seed)]}
                for seed in V4_MODEL_SEEDS
            ],
            "runs": rq3_runs,
            "group_persistence_excess_seed_summary": rq3_seed_summary,
            "interpretation": "descriptive_mechanism_evidence_not_causal",
        },
        "fitted_model_runs": fitted_models,
        "execution_controls": asdict(controls),
    }


def collect_provenance(
    root: Path,
    *,
    environment: str,
    input_paths: Sequence[Path],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "frozen_v3_commit": "14f6db063d09c2297ae6de2ed7b7619b5453f478",
        "frozen_v3_tag": "pre-outcome-phase-1e-b-ready-2026-09-17",
        "interpreter": sys.executable,
        "runtime_versions": verify_runtime(),
        "environment": environment,
        "input_artifacts": [
            {"path": str(path), "sha256": sha256_file(path)} for path in input_paths
        ],
        "configuration_hashes": {
            "v3_preregistration": sha256_file(root / "preregistration/analysis_spec_frozen_v3.md"),
            "v4_amendment": sha256_file(root / "preregistration/analysis_spec_preoutcome_v4.md"),
            "implementation_manifest": sha256_file(root / "configs/implementation_manifest.yaml"),
            "v4_cross_family": sha256_file(root / "configs/v4_cross_family.yaml"),
            "runtime_lock": sha256_file(root / "configs/runtime_lock.json"),
        },
        "model_seeds": list(V4_MODEL_SEEDS),
        "outcome_analysis_started": manifest["access_provenance"]["outcome_analysis_started"],
    }


def write_result_bundle(
    output_dir: Path,
    *,
    results: Mapping[str, Any],
    provenance: Mapping[str, Any],
    configuration_snapshots: Mapping[str, str] | None = None,
) -> None:
    """Write a new result bundle without overwriting any path or frozen provenance."""
    if output_dir.exists():
        raise ConfigurationError(f"Refusing to overwrite existing results path: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "results.json").write_text(
        json.dumps(results, default=_json_default, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, default=_json_default, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (output_dir / "execution.log").write_text(
        f"completed_utc={datetime.now(timezone.utc).isoformat()}\nstatus=complete\n", encoding="utf-8",
    )
    if configuration_snapshots:
        snapshot_dir = output_dir / "configuration_snapshot"
        snapshot_dir.mkdir()
        for name, content in configuration_snapshots.items():
            if Path(name).name != name:
                raise ConfigurationError("Configuration snapshot names must be plain filenames")
            (snapshot_dir / name).write_text(content, encoding="utf-8")


def execute_real_confirmation(
    root: Path,
    *,
    environment: str,
    input_paths: Sequence[Path],
    output_dir: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute one real environment only after the canonical start-state commit."""
    verify_runtime()
    if sys.executable != EXPECTED_INTERPRETER:
        raise ConfigurationError("Confirmation must use the frozen project interpreter")
    if sha256_file(root / "preregistration/analysis_spec_frozen_v3.md") != FROZEN_HASH:
        raise ConfigurationError("Frozen v3 preregistration hash mismatch")
    validation_manifest = deepcopy(dict(manifest))
    validation_manifest["access_provenance"]["outcome_analysis_started"] = False
    validation = validate_manifest(validation_manifest, require_ready=True)
    if not validation.ready:
        raise ConfigurationError("Manifest is not READY")
    if manifest["access_provenance"]["outcome_analysis_started"] is not True:
        raise ConfigurationError("Real confirmation is blocked until outcome_analysis_started is committed true")
    phase2_root = (root / "results" / "phase2").resolve()
    resolved_output = output_dir.resolve()
    if not resolved_output.is_relative_to(phase2_root) or resolved_output == phase2_root:
        raise ConfigurationError("Real confirmation output must be a new child of results/phase2")
    if output_dir.exists():
        raise ConfigurationError(f"Unexpected existing results path: {output_dir}")
    provenance = collect_provenance(
        root, environment=environment, input_paths=input_paths, manifest=manifest,
    )
    frame = load_environment_data(environment, input_paths, manifest)
    controls = ExecutionControls(
        manifest["null_reference"]["permutation_replicates"],
        manifest["null_reference"]["rng_seed"],
        manifest["bootstrap"]["replicates"],
        manifest["bootstrap"]["rng_seed"],
        False,
    )
    results = run_confirmation_frame(
        frame, environment=environment, manifest=manifest, controls=controls,
    )
    write_result_bundle(
        output_dir,
        results=results,
        provenance=provenance,
        configuration_snapshots={
            "implementation_manifest.yaml": (root / "configs/implementation_manifest.yaml").read_text(encoding="utf-8"),
            "v4_cross_family.yaml": (root / "configs/v4_cross_family.yaml").read_text(encoding="utf-8"),
            "runtime_lock.json": (root / "configs/runtime_lock.json").read_text(encoding="utf-8"),
        },
    )
    return results
