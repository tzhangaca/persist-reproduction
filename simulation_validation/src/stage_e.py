"""Stage E preflight and non-estimability validation infrastructure."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.confirmation import (
    EnvironmentFields,
    ExecutionControls,
    _context_frame,
    _persistence_for_population,
    canonical_binary_label,
    evaluate_model_scores,
)
from fp_persistence.null_reference import primary_context_hierarchy
from fp_persistence.operating_point import exact_budget_k, select_exact_legitimate_fraction
from fp_persistence.persistence import compute_repeat_fp_by_entity
from fp_persistence.temporal import make_temporal_split


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_e.json"
MANIFEST_PATH = ROOT / "configs" / "implementation_manifest.yaml"
OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_e"
ENVIRONMENT = "fraud_detection_handbook"
NO_UNRESOLVABLE_CASE = "NO_UNRESOLVABLE_PRODUCTION_STRATIFICATION_CASE_IDENTIFIED"

FIELDS = EnvironmentFields(
    entity="entity",
    timestamp="timestamp",
    label="label",
    amount="amount",
    event_id="transaction_id",
    coarse_context=None,
)


def _load_stage_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _controls(stage_config: Mapping[str, Any]) -> ExecutionControls:
    return ExecutionControls(
        permutation_replicates=int(stage_config["synthetic_permutation_replicates"]),
        permutation_seed=int(stage_config["synthetic_permutation_seed"]),
        bootstrap_replicates=1,
        bootstrap_seed=1,
        synthetic_fixture=True,
    )


def _initial_result() -> dict[str, Any]:
    return {
        "persistence_estimable": False,
        "full_pipeline_estimable": False,
        "primary_status_code": None,
        "primary_status_message": None,
        "audit_transaction_count": 0,
        "legitimate_transaction_count": 0,
        "fraud_transaction_count": 0,
        "eligible_entity_count": 0,
        "entity_count_total": 0,
        "entity_count_exposure_1": 0,
        "entity_count_exposure_2_to_4": 0,
        "entity_count_exposure_5_to_19": 0,
        "entity_count_exposure_20_plus": 0,
        "minimum_exposure": None,
        "median_exposure": None,
        "maximum_exposure": None,
        "final_stratum_count": 0,
        "fallback_used": False,
        "fallback_description": "not_evaluated",
        "preferred_conditioning_structure": [
            list(level) for level in primary_context_hierarchy(ENVIRONMENT)
        ],
        "final_conditioning_structure": [],
        "final_K_s": {},
        "budget_k": None,
        "model_scores_available": False,
        "classification_metrics_estimable": False,
        "repeat_fp_entity_count": None,
        "repeat_fp_proportion": None,
        "pipeline_component_status": {
            "audit_window": "NOT_EVALUATED",
            "model_scores": "NOT_EVALUATED",
            "fixed_budget": "NOT_EVALUATED",
            "stratification": "NOT_EVALUATED",
            "persistence": "NOT_EVALUATED",
            "roc_auc": "NOT_EVALUATED",
            "pr_auc": "NOT_EVALUATED",
            "model_fitting": "NOT_EVALUATED_SUPPLIED_SCORES_PREFLIGHT",
        },
        "blocking_conditions": [],
        "warnings": [],
    }


def _exposure_summary(entity_frame: pd.DataFrame) -> dict[str, Any]:
    exposure = entity_frame["legitimate_exposure"].astype(int)
    if exposure.empty:
        return {
            "entity_count_total": 0,
            "entity_count_exposure_1": 0,
            "entity_count_exposure_2_to_4": 0,
            "entity_count_exposure_5_to_19": 0,
            "entity_count_exposure_20_plus": 0,
            "minimum_exposure": None,
            "median_exposure": None,
            "maximum_exposure": None,
        }
    return {
        "entity_count_total": int(len(exposure)),
        "entity_count_exposure_1": int((exposure == 1).sum()),
        "entity_count_exposure_2_to_4": int(exposure.between(2, 4).sum()),
        "entity_count_exposure_5_to_19": int(exposure.between(5, 19).sum()),
        "entity_count_exposure_20_plus": int((exposure >= 20).sum()),
        "minimum_exposure": int(exposure.min()),
        "median_exposure": float(exposure.median()),
        "maximum_exposure": int(exposure.max()),
    }


def _finish_status(
    result: dict[str, Any], *, code: str, message: str, blocking: Sequence[str] = (),
) -> dict[str, Any]:
    result["primary_status_code"] = code
    result["primary_status_message"] = message
    result["blocking_conditions"] = list(blocking)
    return result


def preflight_check(
    data: pd.DataFrame,
    manifest: Mapping[str, Any],
    *,
    scores: Sequence[float],
    fields: EnvironmentFields = FIELDS,
    environment: str = ENVIRONMENT,
    controls: ExecutionControls,
) -> dict[str, Any]:
    """Check persistence estimability separately from full score-evaluation executability.

    The function delegates temporal filtering, exact-budget selection, entity eligibility,
    conditioning fallback, and persistence calculation to frozen production functions.
    Supplied scores stand in for an already-fitted model; model fitting is not attempted.
    """
    result = _initial_result()
    score_values = np.asarray(scores, dtype=float)
    if len(score_values) != len(data):
        raise ConfigurationError("Preflight score vector must align with the full input frame")
    result["model_scores_available"] = bool(len(data) and np.isfinite(score_values).all())
    result["pipeline_component_status"]["model_scores"] = (
        "AVAILABLE_SUPPLIED" if result["model_scores_available"] else "NOT_AVAILABLE"
    )
    if data.empty:
        result["pipeline_component_status"]["audit_window"] = "EMPTY"
        result["pipeline_component_status"]["persistence"] = "NOT_ESTIMABLE_EMPTY_AUDIT_WINDOW"
        result["pipeline_component_status"]["roc_auc"] = "NOT_ESTIMABLE_EMPTY_AUDIT_WINDOW"
        result["pipeline_component_status"]["pr_auc"] = "NOT_ESTIMABLE_EMPTY_AUDIT_WINDOW"
        return _finish_status(
            result,
            code="EMPTY_AUDIT_WINDOW",
            message="The configured audit window contains zero transactions.",
            blocking=("EMPTY_AUDIT_WINDOW",),
        )

    canonical = data.copy()
    canonical[fields.label] = canonical_binary_label(canonical[fields.label], environment=environment)
    split = make_temporal_split(
        canonical[fields.timestamp],
        audit_days=manifest["temporal_design"]["audit_days"],
        validation_days=manifest["temporal_design"]["validation_days"],
    )
    training = canonical.loc[split.training].copy()
    validation = canonical.loc[split.validation].copy()
    audit = canonical.loc[split.audit].copy()
    aligned_scores = pd.Series(score_values, index=canonical.index, dtype=float)
    audit_scores = aligned_scores.loc[audit.index].to_numpy()
    result["audit_transaction_count"] = int(len(audit))
    result["pipeline_component_status"]["audit_window"] = "AVAILABLE"
    if audit.empty:
        result["pipeline_component_status"]["audit_window"] = "EMPTY"
        result["pipeline_component_status"]["persistence"] = "NOT_ESTIMABLE_EMPTY_AUDIT_WINDOW"
        result["pipeline_component_status"]["roc_auc"] = "NOT_ESTIMABLE_EMPTY_AUDIT_WINDOW"
        result["pipeline_component_status"]["pr_auc"] = "NOT_ESTIMABLE_EMPTY_AUDIT_WINDOW"
        return _finish_status(
            result,
            code="EMPTY_AUDIT_WINDOW",
            message="The production temporal split produced an empty audit window.",
            blocking=("EMPTY_AUDIT_WINDOW",),
        )

    legitimate_mask = audit[fields.label].eq(0)
    legitimate = audit.loc[legitimate_mask].copy()
    result["legitimate_transaction_count"] = int(legitimate_mask.sum())
    result["fraud_transaction_count"] = int(audit[fields.label].eq(1).sum())
    unique_labels = set(audit[fields.label].astype(int).unique())
    metrics_estimable = result["model_scores_available"] and unique_labels == {0, 1}
    result["classification_metrics_estimable"] = metrics_estimable
    if metrics_estimable:
        # Execute the same metric functions as the frozen evaluator, but do not retain values.
        average_precision_score(audit[fields.label].to_numpy(dtype=int), audit_scores)
        roc_auc_score(audit[fields.label].to_numpy(dtype=int), audit_scores)
        result["pipeline_component_status"]["roc_auc"] = "ESTIMABLE"
        result["pipeline_component_status"]["pr_auc"] = "ESTIMABLE"
    else:
        reason = "NOT_ESTIMABLE_SINGLE_CLASS" if len(unique_labels) == 1 else "NOT_ESTIMABLE_NO_SCORES"
        result["pipeline_component_status"]["roc_auc"] = reason
        result["pipeline_component_status"]["pr_auc"] = reason

    operating_config = manifest["operating_point"]["primary"]
    try:
        result["budget_k"] = exact_budget_k(len(legitimate), operating_config)
    except ConfigurationError as error:
        result["pipeline_component_status"]["fixed_budget"] = "INVALID"
        result["pipeline_component_status"]["persistence"] = "NOT_ESTIMABLE_INVALID_BUDGET"
        return _finish_status(
            result,
            code="INVALID_BUDGET",
            message=str(error),
            blocking=("INVALID_BUDGET",),
        )
    result["pipeline_component_status"]["fixed_budget"] = "VALID"

    if legitimate.empty:
        result["pipeline_component_status"]["stratification"] = "NOT_APPLICABLE_NO_LEGITIMATE_TRANSACTIONS"
        result["pipeline_component_status"]["persistence"] = "NOT_ESTIMABLE_NO_LEGITIMATE_TRANSACTIONS"
        return _finish_status(
            result,
            code="NO_LEGITIMATE_TRANSACTIONS",
            message="The audit window contains no legitimate transactions.",
            blocking=("NO_LEGITIMATE_TRANSACTIONS",),
        )

    audit_with_scores = audit.copy()
    audit_with_scores["__score"] = audit_scores
    audit_with_scores["__legitimate"] = legitimate_mask
    try:
        selection = select_exact_legitimate_fraction(
            audit_with_scores,
            score_column="__score",
            legitimate_column="__legitimate",
            transaction_id_column=fields.event_id,
            operating_point_config=operating_config,
        )
    except ConfigurationError as error:
        result["pipeline_component_status"]["fixed_budget"] = "INVALID"
        result["pipeline_component_status"]["persistence"] = "NOT_ESTIMABLE_INVALID_BUDGET"
        return _finish_status(
            result,
            code="INVALID_BUDGET",
            message=str(error),
            blocking=("INVALID_BUDGET",),
        )

    exposure_frame = legitimate[[fields.entity, fields.event_id]].copy()
    exposure_frame["legitimate"] = True
    exposure_frame["false_positive"] = exposure_frame[fields.event_id].isin(
        set(selection.transaction_ids)
    ).astype("int8")
    entity_frame = compute_repeat_fp_by_entity(
        exposure_frame,
        entity_column=fields.entity,
        legitimate_column="legitimate",
        false_positive_column="false_positive",
        exposure_min=manifest["population"]["primary_legitimate_exposure_min"],
        exposure_max=manifest["population"]["primary_legitimate_exposure_max"],
        minimum_false_positives=manifest["repeat_fp"]["minimum_false_positives"],
    )
    result.update(_exposure_summary(entity_frame))
    result["eligible_entity_count"] = int(entity_frame["eligible"].sum())

    training_legitimate = training.loc[training[fields.label].eq(0)]
    try:
        from fp_persistence.null_reference import fit_training_amount_bins

        amount_bins = fit_training_amount_bins(training_legitimate[fields.amount])
        context = _context_frame(
            legitimate,
            fields=fields,
            amount_bins=amount_bins,
            include_coarse=fields.coarse_context is not None,
            minimum_stratum_size=manifest["null_reference"]["minimum_stratum_size"],
        )
    except ConfigurationError as error:
        result["pipeline_component_status"]["stratification"] = "INVALID"
        result["pipeline_component_status"]["persistence"] = "NOT_ESTIMABLE_INVALID_STRATIFICATION"
        return _finish_status(
            result,
            code="INVALID_STRATIFICATION",
            message=str(error),
            blocking=("INVALID_STRATIFICATION",),
        )

    transaction_context = legitimate[[fields.event_id]].join(
        context[["final_stratum_id", "fallback_level", "final_stratum_size"]]
    )
    transaction_context["false_positive"] = transaction_context[fields.event_id].isin(
        set(selection.transaction_ids)
    ).astype("int8")
    groups = []
    for stratum, group in transaction_context.groupby("final_stratum_id", sort=True):
        groups.append({
            "final_stratum_id": str(stratum),
            "fallback_level": int(group["fallback_level"].iloc[0]),
            "transaction_count": int(len(group)),
            "K_s": int(group["false_positive"].sum()),
        })
    fallback_levels = sorted({group["fallback_level"] for group in groups if group["fallback_level"] > 1})
    result["final_conditioning_structure"] = groups
    result["final_stratum_count"] = len(groups)
    result["final_K_s"] = {group["final_stratum_id"]: group["K_s"] for group in groups}
    result["fallback_used"] = bool(fallback_levels)
    result["fallback_description"] = (
        "production_residual_fallback_levels_" + "_".join(map(str, fallback_levels))
        if fallback_levels else "production_preferred_conditioning_only"
    )
    result["pipeline_component_status"]["stratification"] = "VALID"

    primary, production_entities = _persistence_for_population(
        legitimate,
        fields=fields,
        selected_ids=selection.transaction_ids,
        context=context,
        entity_column=fields.entity,
        exposure_min=manifest["population"]["primary_legitimate_exposure_min"],
        exposure_max=manifest["population"]["primary_legitimate_exposure_max"],
        controls=controls,
    )
    production_eligible = int(production_entities["eligible"].sum())
    if production_eligible != result["eligible_entity_count"]:
        raise AssertionError("Preflight and production eligible-entity logic diverged")
    if primary.get("status") == "NOT_ESTIMABLE":
        result["pipeline_component_status"]["persistence"] = "NOT_ESTIMABLE_NO_ELIGIBLE_ENTITIES"
        return _finish_status(
            result,
            code="NO_ELIGIBLE_ENTITIES",
            message="No entity satisfies the frozen primary exposure range of 5–19 legitimate transactions.",
            blocking=("NO_ELIGIBLE_ENTITIES",),
        )

    result["persistence_estimable"] = True
    result["repeat_fp_entity_count"] = int(primary["repeated_fp_entity_count"])
    result["repeat_fp_proportion"] = float(primary["observed_repeat_fp_proportion"])
    result["pipeline_component_status"]["persistence"] = "ESTIMABLE"
    if result["budget_k"] == 0:
        result["warnings"].append("ZERO_BUDGET_STRUCTURAL_ZERO_PERSISTENCE")
        if primary["observed_expected_ratio"] != primary["observed_expected_ratio"]:
            result["warnings"].append("OBSERVED_EXPECTED_RATIO_UNDEFINED_ZERO_OVER_ZERO")
    result["full_pipeline_estimable"] = bool(metrics_estimable and result["model_scores_available"])
    if not metrics_estimable:
        return _finish_status(
            result,
            code="PERSISTENCE_ESTIMABLE_CLASSIFICATION_METRICS_NOT_ESTIMABLE",
            message=(
                "The persistence quantity is estimable from legitimate transactions and supplied scores, "
                "but the frozen ROC-AUC/PR-AUC evaluation requires both audit outcome classes."
            ),
            blocking=("CLASSIFICATION_METRICS_REQUIRE_BOTH_OUTCOME_CLASSES",),
        )
    return _finish_status(
        result,
        code="OK",
        message="Persistence and the supplied-score empirical evaluation pipeline are estimable.",
    )


def _row(
    transaction_id: str,
    *,
    timestamp: pd.Timestamp,
    entity: str,
    label: int,
    amount: float,
    score: float,
) -> dict[str, Any]:
    return {
        "transaction_id": transaction_id,
        "timestamp": timestamp,
        "entity": entity,
        "label": label,
        "amount": amount,
        "score": score,
    }


def _full_frame(audit_rows: list[dict[str, Any]]) -> pd.DataFrame:
    origin = pd.Timestamp("2026-01-01")
    rows = [
        _row(
            f"TRAIN-{index:03d}", timestamp=origin, entity=f"TRAIN-E{index:03d}",
            label=0, amount=float(index), score=0.1,
        )
        for index in range(101)
    ]
    for day in range(1, 32):
        rows.append(_row(
            f"VAL-{day:02d}", timestamp=origin + pd.Timedelta(days=day),
            entity=f"VAL-E{day:02d}", label=0, amount=50.0, score=0.2,
        ))
    audit_origin = origin + pd.Timedelta(days=32)
    for item in audit_rows:
        item = dict(item)
        day = int(item.pop("audit_day"))
        hour = int(item.pop("hour", 12))
        item["timestamp"] = audit_origin + pd.Timedelta(days=day, hours=hour)
        rows.append(item)
    frame = pd.DataFrame(rows)
    return frame.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)


def build_stage_e_fixtures() -> dict[str, pd.DataFrame]:
    """Build deterministic full-history frames whose last 31 days are the audit period."""
    e1 = []
    for day in range(31):
        for offset in range(2):
            e1.append(_row(
                f"E1-L-{day:02d}-{offset}", timestamp=pd.NaT,
                entity=f"E1-UNIQUE-{day:02d}-{offset}", label=0, amount=10.0,
                score=0.99 if day == 0 and offset == 0 else 0.1,
            ) | {"audit_day": day})
    e1.append(_row(
        "E1-F", timestamp=pd.NaT, entity="E1-FRAUD", label=1, amount=20.0, score=0.5,
    ) | {"audit_day": 30})

    e2 = []
    for day in range(30):
        e2.append(_row(
            f"E2-B-{day:02d}", timestamp=pd.NaT, entity=f"E2-U-{day:02d}",
            label=0, amount=10.0, score=0.1,
        ) | {"audit_day": day})
    for index in range(20):
        e2.append(_row(
            f"E2-L-{index:02d}", timestamp=pd.NaT,
            entity="E2-A" if index < 5 else f"E2-U-LAST-{index:02d}",
            label=0, amount=10.0, score=0.99 if index == 0 else 0.1,
        ) | {"audit_day": 30})
    e2.append(_row(
        "E2-F", timestamp=pd.NaT, entity="E2-FRAUD", label=1, amount=20.0, score=0.5,
    ) | {"audit_day": 30})

    e4 = [
        _row(
            f"E4-F-{day:02d}", timestamp=pd.NaT, entity=f"E4-FRAUD-{day:02d}",
            label=1, amount=20.0, score=0.5,
        ) | {"audit_day": day}
        for day in range(31)
    ]

    e5 = [
        _row(
            f"E5-F-{day:02d}", timestamp=pd.NaT, entity=f"E5-FRAUD-{day:02d}",
            label=1, amount=20.0, score=0.2,
        ) | {"audit_day": day}
        for day in range(30)
    ]
    context_specs = ((20, 1, 10.0), (10, 7, 10.0), (10, 7, 90.0), (5, 13, 50.0))
    entities = ["E5-A"] * 5 + ["E5-B"] * 6 + ["E5-C"] * 7 + ["E5-D"] * 27
    cursor = 0
    for count, hour, amount in context_specs:
        for _ in range(count):
            e5.append(_row(
                f"E5-L-{cursor:02d}", timestamp=pd.NaT, entity=entities[cursor],
                label=0, amount=amount, score=0.99 if cursor == 0 else 0.1,
            ) | {"audit_day": 30, "hour": hour})
            cursor += 1

    e7 = []
    for day in range(30):
        e7.append(_row(
            f"E7-B-{day:02d}", timestamp=pd.NaT, entity=f"E7-U-{day:02d}",
            label=0, amount=10.0, score=0.1,
        ) | {"audit_day": day})
    last_entities = ["E7-A"] * 5 + ["E7-B"] * 5 + ["E7-C"] * 20 + [f"E7-U-LAST-{i:02d}" for i in range(40)]
    for index, entity in enumerate(last_entities):
        e7.append(_row(
            f"E7-L-{index:02d}", timestamp=pd.NaT, entity=entity,
            label=0, amount=10.0, score=1.0 - index / 1000 if index < 2 else 0.1,
        ) | {"audit_day": 30})

    e8 = []
    for day in range(24):
        e8.append(_row(
            f"E8-L-{day:02d}", timestamp=pd.NaT,
            entity="E8-A" if day < 5 else f"E8-U-{day:02d}",
            label=0, amount=10.0, score=0.9 - day / 100,
        ) | {"audit_day": day})
    for day in range(24, 31):
        e8.append(_row(
            f"E8-F-{day:02d}", timestamp=pd.NaT, entity=f"E8-FRAUD-{day:02d}",
            label=1, amount=20.0, score=0.5,
        ) | {"audit_day": day})

    empty = pd.DataFrame(columns=["transaction_id", "timestamp", "entity", "label", "amount", "score"])
    return {
        "E1_NO_ELIGIBLE_ENTITIES": _full_frame(e1),
        "E2_ESTIMABLE_ZERO_PERSISTENCE": _full_frame(e2),
        "E3_EMPTY_AUDIT_WINDOW": empty,
        "E4_NO_LEGITIMATE_TRANSACTIONS": _full_frame(e4),
        "E5_PRODUCTION_FALLBACK": _full_frame(e5),
        "E7_SINGLE_CLASS_AUDIT": _full_frame(e7),
        "E8_ZERO_BUDGET": _full_frame(e8),
    }


def _full_pipeline_probe(
    frame: pd.DataFrame, manifest: Mapping[str, Any], controls: ExecutionControls,
) -> dict[str, Any]:
    split = make_temporal_split(
        frame[FIELDS.timestamp],
        audit_days=manifest["temporal_design"]["audit_days"],
        validation_days=manifest["temporal_design"]["validation_days"],
    )
    training = frame.loc[split.training].copy()
    validation = frame.loc[split.validation].copy()
    audit = frame.loc[split.audit].copy()
    try:
        evaluate_model_scores(
            environment=ENVIRONMENT,
            audit=audit,
            validation=validation,
            audit_scores=audit["score"].to_numpy(dtype=float),
            validation_scores=validation["score"].to_numpy(dtype=float),
            training=training,
            fields=FIELDS,
            manifest=manifest,
            controls=controls,
        )
    except ConfigurationError as error:
        return {"completed": False, "exception_type": type(error).__name__, "message": str(error)}
    return {"completed": True, "exception_type": None, "message": None}


def run_stage_e(*, write_outputs: bool = True) -> dict[str, Any]:
    stage_config = _load_stage_config()
    manifest = load_manifest(MANIFEST_PATH)
    controls = _controls(stage_config)
    fixtures = build_stage_e_fixtures()
    results: dict[str, Any] = {}
    for fixture_id, frame in fixtures.items():
        result = preflight_check(
            frame,
            manifest,
            scores=frame["score"].to_numpy(dtype=float),
            controls=controls,
        )
        result["fixture_id"] = fixture_id
        results[fixture_id] = result

    results["E6_UNRESOLVABLE_STRATIFICATION"] = {
        "fixture_id": "E6_UNRESOLVABLE_STRATIFICATION",
        "finding": NO_UNRESOLVABLE_CASE,
        "primary_status_code": NO_UNRESOLVABLE_CASE,
        "production_reason": (
            "With the frozen hierarchy and required context fields present, production "
            "build_context_strata accepts every residual row at the final calendar-day level."
        ),
    }

    e7_probe = _full_pipeline_probe(fixtures["E7_SINGLE_CLASS_AUDIT"], manifest, controls)
    results["E7_SINGLE_CLASS_AUDIT"]["production_full_pipeline_probe"] = e7_probe

    e8 = results["E8_ZERO_BUDGET"]
    written_k = math.floor(0.02 * e8["legitimate_transaction_count"] + 0.5)
    e8["k_zero_semantics"] = {
        "frozen_implementation_budget_k": e8["budget_k"],
        "written_method_budget_k": written_k,
        "implementation_and_written_method_agree": e8["budget_k"] == written_k == 0,
        "frozen_implementation_behavior": "STRUCTURAL_ZERO_PERSISTENCE_ESTIMABLE",
        "written_method_behavior": "EXACT_ZERO_FLAG_BUDGET_WITH_ELIGIBLE_DENOMINATOR",
        "written_method_evidence": (
            "Pre-outcome v4 defines K=floor(0.02*N_legitimate+0.5) with no positive-K override; "
            "v3 defines repeat-FP proportion among eligible entities at that exact budget."
        ),
    }

    checks = {
        "E1_no_eligible_not_zero": (
            not results["E1_NO_ELIGIBLE_ENTITIES"]["persistence_estimable"]
            and results["E1_NO_ELIGIBLE_ENTITIES"]["primary_status_code"] == "NO_ELIGIBLE_ENTITIES"
            and results["E1_NO_ELIGIBLE_ENTITIES"]["repeat_fp_proportion"] is None
        ),
        "E2_estimable_zero": (
            results["E2_ESTIMABLE_ZERO_PERSISTENCE"]["persistence_estimable"]
            and results["E2_ESTIMABLE_ZERO_PERSISTENCE"]["repeat_fp_proportion"] == 0.0
        ),
        "E3_empty_explicit": results["E3_EMPTY_AUDIT_WINDOW"]["primary_status_code"] == "EMPTY_AUDIT_WINDOW",
        "E4_no_legitimate_explicit": (
            results["E4_NO_LEGITIMATE_TRANSACTIONS"]["primary_status_code"] == "NO_LEGITIMATE_TRANSACTIONS"
            and results["E4_NO_LEGITIMATE_TRANSACTIONS"]["budget_k"] == 0
        ),
        "E5_production_fallback_recorded": (
            results["E5_PRODUCTION_FALLBACK"]["fallback_used"]
            and {group["fallback_level"] for group in results["E5_PRODUCTION_FALLBACK"]["final_conditioning_structure"]}
            == {1, 2, 3}
        ),
        "E6_no_genuine_case_fabricated": results["E6_UNRESOLVABLE_STRATIFICATION"]["finding"] == NO_UNRESOLVABLE_CASE,
        "E7_estimability_distinction_verified": (
            results["E7_SINGLE_CLASS_AUDIT"]["persistence_estimable"]
            and not results["E7_SINGLE_CLASS_AUDIT"]["classification_metrics_estimable"]
            and not results["E7_SINGLE_CLASS_AUDIT"]["full_pipeline_estimable"]
            and results["E7_SINGLE_CLASS_AUDIT"]["primary_status_code"]
            == "PERSISTENCE_ESTIMABLE_CLASSIFICATION_METRICS_NOT_ESTIMABLE"
            and e7_probe["message"] == "Audit discrimination metrics require both outcome classes"
        ),
        "E8_implementation_and_written_method_agree": (
            e8["persistence_estimable"]
            and e8["repeat_fp_proportion"] == 0.0
            and e8["k_zero_semantics"]["implementation_and_written_method_agree"]
        ),
    }
    payload = {
        "stage": "E",
        "purpose": "preflight_and_non_estimability_validation",
        "post_confirmatory_method_validation_infrastructure": True,
        "fixtures": results,
        "validation_checks": checks,
        "validation_status": "PASS" if all(checks.values()) else "FAIL",
        "production_functions_reused": [
            "make_temporal_split",
            "canonical_binary_label",
            "exact_budget_k",
            "select_exact_legitimate_fraction",
            "compute_repeat_fp_by_entity",
            "fit_training_amount_bins",
            "confirmation._context_frame",
            "primary_context_hierarchy",
            "confirmation._persistence_for_population",
            "confirmation.evaluate_model_scores",
            "sklearn.metrics.average_precision_score",
            "sklearn.metrics.roc_auc_score",
        ],
        "unimplemented_later_stages": ["N", "H", "C", "RQ2-resolution"],
    }
    if write_outputs:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "stage_e_results.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        columns = [
            "fixture_id", "persistence_estimable", "full_pipeline_estimable",
            "primary_status_code", "audit_transaction_count", "legitimate_transaction_count",
            "fraud_transaction_count", "eligible_entity_count", "budget_k", "fallback_used",
            "classification_metrics_estimable",
        ]
        with (OUTPUT_DIR / "stage_e_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for fixture_id in (
                "E1_NO_ELIGIBLE_ENTITIES", "E2_ESTIMABLE_ZERO_PERSISTENCE",
                "E3_EMPTY_AUDIT_WINDOW", "E4_NO_LEGITIMATE_TRANSACTIONS",
                "E5_PRODUCTION_FALLBACK", "E6_UNRESOLVABLE_STRATIFICATION",
                "E7_SINGLE_CLASS_AUDIT", "E8_ZERO_BUDGET",
            ):
                item = results[fixture_id]
                writer.writerow({column: item.get(column, "") for column in columns})
    return payload


def main() -> None:
    payload = run_stage_e(write_outputs=True)
    print(json.dumps({
        "validation_status": payload["validation_status"],
        "fixture_status_codes": {
            key: value["primary_status_code"] for key, value in payload["fixtures"].items()
        },
        "output": str(OUTPUT_DIR / "stage_e_results.json"),
    }, indent=2, sort_keys=True))
    if payload["validation_status"] != "PASS":
        raise SystemExit("Stage E validation failed")


if __name__ == "__main__":
    main()
