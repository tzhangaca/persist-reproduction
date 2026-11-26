from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import pytest

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.confirmation import (
    CROSS_FAMILY_INTERPRETATION_NOT_APPLICABLE,
    FAMILY_CLASSIFICATION_NOT_APPLICABLE,
    NOT_ESTIMABLE,
    ZERO_ELIGIBLE_ENTITIES,
    EnvironmentFields,
    ExecutionControls,
    _json_default,
    _persistence_for_population,
    collect_provenance,
    run_confirmation_frame,
    write_result_bundle,
)
from fp_persistence.features import derive_common_temporal_features
from fp_persistence.schema import NullReference


def synthetic_fdh_frame() -> pd.DataFrame:
    rows = []
    event_id = 0
    start = pd.Timestamp("2025-01-01")
    for day in range(100):
        for within_day in range(8):
            timestamp = start + pd.Timedelta(days=day, hours=within_day * 3)
            rows.append(
                {
                    "TRANSACTION_ID": event_id,
                    "TX_DATETIME": timestamp,
                    "CUSTOMER_ID": event_id % 40,
                    "TX_AMOUNT": float(10 + (event_id % 17)),
                    "TX_FRAUD": int(event_id % 11 == 0),
                    "__synthetic_fixture__": True,
                }
            )
            event_id += 1
    frame = pd.DataFrame(rows)
    return pd.concat([frame, derive_common_temporal_features(frame["TX_DATETIME"])], axis=1)


def synthetic_fdh_frame_with_empty_primary_stratum() -> pd.DataFrame:
    frame = synthetic_fdh_frame()
    later = frame["TX_DATETIME"] >= pd.Timestamp("2025-02-08")
    frame.loc[later, "CUSTOMER_ID"] = frame.loc[later, "TRANSACTION_ID"] % 80
    return frame


@pytest.fixture(scope="module")
def synthetic_result():
    manifest = load_manifest("configs/implementation_manifest.yaml")
    before = deepcopy(manifest)
    result = run_confirmation_frame(
        synthetic_fdh_frame(),
        environment="fraud_detection_handbook",
        manifest=manifest,
        controls=ExecutionControls(5, 2026091601, 5, 2026091602, synthetic_fixture=True),
    )
    assert manifest == before
    return result


@pytest.fixture(scope="module")
def non_estimable_synthetic_result():
    manifest = load_manifest("configs/implementation_manifest.yaml")
    before = deepcopy(manifest)
    result = run_confirmation_frame(
        synthetic_fdh_frame_with_empty_primary_stratum(),
        environment="fraud_detection_handbook",
        manifest=manifest,
        controls=ExecutionControls(5, 2026091601, 5, 2026091602, synthetic_fixture=True),
    )
    assert manifest == before
    return result


def test_full_synthetic_confirmation_runner_covers_rq1_rq2_rq3(synthetic_result):
    assert len(synthetic_result["rq1_cross_family"]["runs"]) == 12
    assert len(synthetic_result["rq1_cross_family"]["family_summaries"]) == 3
    assert synthetic_result["rq2"]["pair_count"] == 30
    assert len(synthetic_result["rq2"]["model_runs"]) == 12
    assert len(synthetic_result["rq2"]["comparisons"]) == 30
    assert len(synthetic_result["rq3"]["runs"]) == 8
    assert len(synthetic_result["rq3"]["full_base_runs"]) == 4
    assert len(synthetic_result["fitted_model_runs"]) == 28
    assert synthetic_result["execution_controls"]["synthetic_fixture"] is True


def test_estimable_persistence_output_is_exactly_unchanged(monkeypatch):
    legitimate_audit = pd.DataFrame({
        "entity": ["a"] * 5 + ["b"] * 5,
        "event_id": list(range(10)),
    })
    context = pd.DataFrame({"final_stratum_id": ["one"] * 10})
    fields = EnvironmentFields("entity", "timestamp", "label", "amount", "event_id", None)
    reference = NullReference((0.0, 0.5), 0.25, (0.0, 0.5))
    monkeypatch.setattr(
        "fp_persistence.confirmation.simulate_context_reference",
        lambda *args, **kwargs: reference,
    )

    result, _ = _persistence_for_population(
        legitimate_audit,
        fields=fields,
        selected_ids=(0, 1),
        context=context,
        entity_column="entity",
        exposure_min=5,
        exposure_max=19,
        controls=ExecutionControls(2, 1, 2, 2, synthetic_fixture=True),
    )

    assert result == {
        "population": {"exposure_min": 5, "exposure_max": 19},
        "observed_repeat_fp_proportion": 0.5,
        "null_expected_repeat_fp_proportion": 0.25,
        "excess_repeat_fp_percentage_points": 25.0,
        "observed_expected_ratio": 2.0,
        "excess_repeated_fp_entity_count": 0.5,
        "null_interval_95": (0.0, 0.5),
        "eligible_entity_count": 2,
        "repeated_fp_entity_count": 1,
    }


def test_zero_eligible_entities_short_circuits_to_explicit_nullable_result(monkeypatch):
    legitimate_audit = pd.DataFrame({
        "entity": ["a", "a", "b"],
        "event_id": [1, 2, 3],
    })
    context = pd.DataFrame({"final_stratum_id": ["one", "one", "one"]})
    fields = EnvironmentFields("entity", "timestamp", "label", "amount", "event_id", None)

    def unexpected_null(*args, **kwargs):
        raise AssertionError("The permutation null must not run for a zero denominator")

    monkeypatch.setattr("fp_persistence.confirmation.simulate_context_reference", unexpected_null)
    result, _ = _persistence_for_population(
        legitimate_audit,
        fields=fields,
        selected_ids=(),
        context=context,
        entity_column="entity",
        exposure_min=5,
        exposure_max=19,
        controls=ExecutionControls(5, 1, 5, 2, synthetic_fixture=True),
    )

    assert result["status"] == NOT_ESTIMABLE
    assert result["reason"] == ZERO_ELIGIBLE_ENTITIES
    assert result["eligible_entity_count"] == 0
    for field in (
        "observed_repeat_fp_proportion",
        "null_expected_repeat_fp_proportion",
        "excess_repeat_fp_percentage_points",
        "observed_expected_ratio",
        "excess_repeated_fp_entity_count",
        "null_interval_95",
    ):
        assert result[field] is None


def test_non_estimable_primary_assigns_no_family_or_cross_family_classification(
    non_estimable_synthetic_result,
):
    rq1 = non_estimable_synthetic_result["rq1_cross_family"]
    assert rq1["prespecified_interpretation_case"] == CROSS_FAMILY_INTERPRETATION_NOT_APPLICABLE
    assert all(summary["status"] == NOT_ESTIMABLE for summary in rq1["family_summaries"])
    assert all(summary["reason"] == ZERO_ELIGIBLE_ENTITIES for summary in rq1["family_summaries"])
    assert all(
        summary["classification"] == FAMILY_CLASSIFICATION_NOT_APPLICABLE
        for summary in rq1["family_summaries"]
    )
    assert all(summary["median"] is None for summary in rq1["family_summaries"])


def test_non_estimable_runner_continues_rq2_rq3_and_prespecified_sensitivities(
    non_estimable_synthetic_result,
):
    result = non_estimable_synthetic_result
    assert result["rq2"]["pair_count"] == 30
    assert len(result["rq2"]["comparisons"]) == 30
    assert all(item["status"] == NOT_ESTIMABLE for item in result["rq2"]["comparisons"])
    assert all(item["paired_difference_percentage_points"] is None for item in result["rq2"]["comparisons"])
    assert len(result["rq3"]["runs"]) == 8
    assert all(run["primary_rq1"]["status"] == NOT_ESTIMABLE for run in result["rq3"]["runs"])
    assert all(
        summary["status"] == NOT_ESTIMABLE
        for summary in result["rq3"]["group_persistence_excess_seed_summary"].values()
    )
    for run in result["rq1_cross_family"]["runs"]:
        assert run["primary_rq1"]["status"] == NOT_ESTIMABLE
        assert "status" not in run["sensitivities"]["exposure_2_4"]
        assert run["sensitivities"]["exposure_20_plus"]["status"] == NOT_ESTIMABLE


def test_non_estimable_result_serializes_as_strict_json_null(non_estimable_synthetic_result):
    source = non_estimable_synthetic_result
    non_estimable_outputs = {
        "primary": source["rq1_cross_family"]["runs"][0]["primary_rq1"],
        "family_summaries": source["rq1_cross_family"]["family_summaries"],
        "cross_family": source["rq1_cross_family"]["prespecified_interpretation_case"],
        "rq2_seed_summaries": source["rq2"]["seed_stability_summaries"],
        "rq2_comparisons": source["rq2"]["comparisons"],
        "rq3_summaries": source["rq3"]["group_persistence_excess_seed_summary"],
    }
    payload = json.dumps(non_estimable_outputs, default=_json_default, allow_nan=False)
    decoded = json.loads(payload)
    primary = decoded["primary"]
    assert primary["excess_repeat_fp_percentage_points"] is None


def test_result_and_provenance_serialization_refuses_overwrite(tmp_path, synthetic_result):
    output = tmp_path / "phase2-results"
    provenance = {
        "git_commit": "synthetic",
        "interpreter": "/opt/miniconda3/envs/fp_persistence/bin/python",
        "scientific_fixture": True,
    }
    write_result_bundle(output, results=synthetic_result, provenance=provenance)
    assert json.loads((output / "results.json").read_text())["rq2"]["pair_count"] == 30
    assert json.loads((output / "provenance.json").read_text()) == provenance
    assert (output / "execution.log").is_file()
    with pytest.raises(ConfigurationError, match="Refusing to overwrite"):
        write_result_bundle(output, results=synthetic_result, provenance=provenance)

    snapshot_output = tmp_path / "snapshot-results"
    write_result_bundle(
        snapshot_output,
        results=synthetic_result,
        provenance=provenance,
        configuration_snapshots={"frozen.yaml": "key: value\n"},
    )
    assert (snapshot_output / "configuration_snapshot/frozen.yaml").read_text() == "key: value\n"


def test_provenance_serialization_records_runtime_configs_and_input_hash(tmp_path):
    input_path = tmp_path / "synthetic-input.txt"
    input_path.write_text("synthetic-only\n")
    root = Path(__file__).resolve().parents[1]
    manifest = load_manifest(root / "configs/implementation_manifest.yaml")
    provenance = collect_provenance(
        root,
        environment="fraud_detection_handbook",
        input_paths=[input_path],
        manifest=manifest,
    )
    assert provenance["interpreter"] == "/opt/miniconda3/envs/fp_persistence/bin/python"
    assert provenance["runtime_versions"]["python"] == "3.10.19"
    assert provenance["configuration_hashes"]["v3_preregistration"] == manifest["study"]["preregistration_sha256"]
    assert len(provenance["input_artifacts"][0]["sha256"]) == 64


def test_real_controls_cannot_be_changed_by_caller():
    manifest = load_manifest("configs/implementation_manifest.yaml")
    with pytest.raises(ConfigurationError, match="exactly match"):
        run_confirmation_frame(
            synthetic_fdh_frame(),
            environment="fraud_detection_handbook",
            manifest=manifest,
            controls=ExecutionControls(1, 1, 1, 1, synthetic_fixture=False),
        )


def test_v4_amendment_preserves_v3_rq2_rq3_and_outcome_blind_state():
    v4 = load_manifest("configs/v4_cross_family.yaml")
    assert v4["amendment"]["outcome_analysis_started"] is False
    assert v4["rq2"] == {
        "changed": False,
        "allowed_families": ["LGBM-Base", "LGBM-Small", "LGBM-Large"],
        "total_pairs": 30,
        "cross_family_models_prohibited": True,
    }
    assert v4["rq3"]["changed"] is False
    assert v4["rq3"]["configuration"] == "LGBM-Base"
