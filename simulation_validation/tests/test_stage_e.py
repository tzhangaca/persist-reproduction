"""Stage E preflight and non-estimability validation tests."""

from __future__ import annotations

import json

import pytest

from fp_persistence.config import load_manifest
from simulation_validation.src.stage_e import (
    CONFIG_PATH,
    MANIFEST_PATH,
    NO_UNRESOLVABLE_CASE,
    _controls,
    build_stage_e_fixtures,
    preflight_check,
    run_stage_e,
)


@pytest.fixture(scope="module")
def result() -> dict:
    return run_stage_e(write_outputs=False)


def test_e1_no_eligible_entities_is_not_zero_persistence(result):
    item = result["fixtures"]["E1_NO_ELIGIBLE_ENTITIES"]
    assert item["primary_status_code"] == "NO_ELIGIBLE_ENTITIES"
    assert item["eligible_entity_count"] == 0
    assert item["persistence_estimable"] is False
    assert item["repeat_fp_proportion"] is None


def test_e2_zero_observed_persistence_with_eligible_entities_is_estimable(result):
    item = result["fixtures"]["E2_ESTIMABLE_ZERO_PERSISTENCE"]
    assert item["eligible_entity_count"] > 0
    assert item["repeat_fp_entity_count"] == 0
    assert item["repeat_fp_proportion"] == 0.0
    assert item["persistence_estimable"] is True
    assert item["full_pipeline_estimable"] is True
    assert item["primary_status_code"] == "OK"


def test_e3_empty_audit_window_is_explicitly_non_estimable(result):
    item = result["fixtures"]["E3_EMPTY_AUDIT_WINDOW"]
    assert item["audit_transaction_count"] == 0
    assert item["persistence_estimable"] is False
    assert item["full_pipeline_estimable"] is False
    assert item["primary_status_code"] == "EMPTY_AUDIT_WINDOW"


def test_e4_zero_legitimate_transactions_is_explicitly_non_estimable(result):
    item = result["fixtures"]["E4_NO_LEGITIMATE_TRANSACTIONS"]
    assert item["audit_transaction_count"] > 0
    assert item["legitimate_transaction_count"] == 0
    assert item["budget_k"] == 0
    assert item["persistence_estimable"] is False
    assert item["primary_status_code"] == "NO_LEGITIMATE_TRANSACTIONS"


def test_e5_real_production_residual_fallback_is_reused_and_recorded(result):
    item = result["fixtures"]["E5_PRODUCTION_FALLBACK"]
    assert item["fallback_used"] is True
    assert {group["fallback_level"] for group in item["final_conditioning_structure"]} == {1, 2, 3}
    assert item["preferred_conditioning_structure"] == [
        ["calendar_day", "six_hour_block", "amount_bin"],
        ["calendar_day", "six_hour_block"],
        ["calendar_day"],
    ]
    assert sum(item["final_K_s"].values()) == item["budget_k"]


def test_e6_does_not_fabricate_an_unresolvable_sparse_case(result):
    item = result["fixtures"]["E6_UNRESOLVABLE_STRATIFICATION"]
    assert item["finding"] == NO_UNRESOLVABLE_CASE
    assert item["primary_status_code"] == NO_UNRESOLVABLE_CASE


def test_e7_persistence_and_classification_metric_estimability_are_distinct(result):
    item = result["fixtures"]["E7_SINGLE_CLASS_AUDIT"]
    assert item["persistence_estimable"] is True
    assert item["classification_metrics_estimable"] is False
    assert item["full_pipeline_estimable"] is False
    assert item["primary_status_code"] == "PERSISTENCE_ESTIMABLE_CLASSIFICATION_METRICS_NOT_ESTIMABLE"
    assert item["pipeline_component_status"]["model_scores"] == "AVAILABLE_SUPPLIED"
    assert item["pipeline_component_status"]["persistence"] == "ESTIMABLE"
    assert item["pipeline_component_status"]["roc_auc"] == "NOT_ESTIMABLE_SINGLE_CLASS"
    assert item["pipeline_component_status"]["pr_auc"] == "NOT_ESTIMABLE_SINGLE_CLASS"
    assert item["production_full_pipeline_probe"] == {
        "completed": False,
        "exception_type": "ConfigurationError",
        "message": "Audit discrimination metrics require both outcome classes",
    }


def test_e8_zero_budget_matches_implementation_and_written_method(result):
    item = result["fixtures"]["E8_ZERO_BUDGET"]
    semantics = item["k_zero_semantics"]
    assert item["legitimate_transaction_count"] == 24
    assert item["eligible_entity_count"] > 0
    assert item["budget_k"] == 0
    assert item["persistence_estimable"] is True
    assert item["repeat_fp_entity_count"] == 0
    assert item["repeat_fp_proportion"] == 0.0
    assert item["primary_status_code"] == "OK"
    assert semantics["frozen_implementation_budget_k"] == semantics["written_method_budget_k"] == 0
    assert semantics["implementation_and_written_method_agree"] is True


def test_same_deterministic_input_produces_identical_preflight_output():
    stage_config = json.loads(CONFIG_PATH.read_text())
    controls = _controls(stage_config)
    manifest = load_manifest(MANIFEST_PATH)
    fixture = build_stage_e_fixtures()["E2_ESTIMABLE_ZERO_PERSISTENCE"]
    first = preflight_check(fixture, manifest, scores=fixture["score"].to_numpy(), controls=controls)
    second = preflight_check(fixture.copy(), manifest, scores=fixture["score"].to_numpy(), controls=controls)
    assert first == second


def test_stage_e_overall_status_and_scope(result):
    assert result["validation_status"] == "PASS"
    assert result["unimplemented_later_stages"] == ["N", "H", "C", "RQ2-resolution"]
