import inspect

import pandas as pd
import pytest

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.datasets.base import (
    MISSING_TOKEN,
    UNKNOWN_TOKEN,
    apply_categorical_vocabulary,
    fit_training_categorical_vocabulary,
    validate_required_core_fields,
)
from fp_persistence.datasets.ibm import (
    IBM_ENTITY_ID,
    IBM_SOURCE_ROW_ID,
    assign_ibm_source_row_id,
    build_ibm_primary_entity,
    build_ibm_user_only_sensitivity_entity,
    ibm_mcc_as_categorical,
    parse_ibm_amount,
    parse_ibm_core,
)
from fp_persistence.datasets.sparkov import combine_sparkov_sources
from fp_persistence.temporal import make_temporal_split


def ibm_toy():
    return pd.DataFrame({
        "User": [7, 7, 9], "Card": [0, 1, 0], "Year": [2020, 2020, 2021],
        "Month": [1, 12, 2], "Day": [2, 31, 3], "Time": ["03:04", "23:59", "10:11"],
        "Amount": ["$10.25", "$0.50", "$100.00"], "MCC": [5411, 5812, 5411],
        "Is Fraud?": ["No", "No", "Yes"],
    })


def test_ibm_composite_timestamp_and_strict_amount_parser():
    parsed = parse_ibm_core(assign_ibm_source_row_id(ibm_toy()))
    assert list(parsed[IBM_ENTITY_ID]) == [(7, 0), (7, 1), (9, 0)]
    assert list(parsed["__event_timestamp"].dt.strftime("%Y-%m-%d %H:%M")) == [
        "2020-01-02 03:04", "2020-12-31 23:59", "2021-02-03 10:11",
    ]
    assert list(parsed["Amount"]) == [10.25, 0.5, 100.0]
    with pytest.raises(ConfigurationError):
        parse_ibm_amount(pd.Series(["10.25"]))
    with pytest.raises(ConfigurationError):
        parse_ibm_amount(pd.Series(["$not-numeric"]))


def test_ibm_primary_entity_is_collision_free_and_user_sensitivity_is_distinct():
    ambiguous_if_concatenated = pd.DataFrame({"User": [1, 12, 1], "Card": [23, 3, 23]})
    primary = build_ibm_primary_entity(ambiguous_if_concatenated)
    sensitivity = build_ibm_user_only_sensitivity_entity(ambiguous_if_concatenated)
    assert list(primary) == [(1, 23), (12, 3), (1, 23)]
    assert primary.iloc[0] != primary.iloc[1]
    assert primary.iloc[0] == primary.iloc[2]
    assert list(sensitivity) == ["1", "12", "1"]
    assert sensitivity.name == "User" and primary.name == IBM_ENTITY_ID
    with pytest.raises(ConfigurationError):
        build_ibm_primary_entity(pd.DataFrame({"User": [1.5], "Card": [2]}))


def test_ibm_source_row_id_is_assigned_before_sorting_and_filtering():
    identified = assign_ibm_source_row_id(ibm_toy())
    assert list(identified[IBM_SOURCE_ROW_ID]) == [0, 1, 2]
    transformed = identified.sort_values("Amount").loc[lambda frame: frame["User"] == 7]
    assert set(transformed[IBM_SOURCE_ROW_ID]) == {0, 1}
    assert dict(zip(identified["Amount"], identified[IBM_SOURCE_ROW_ID])) == {"$10.25": 0, "$0.50": 1, "$100.00": 2}


def test_mcc_has_categorical_semantics():
    context = ibm_mcc_as_categorical(pd.Series([5411, 5812]))
    assert str(context.dtype) == "string"
    assert list(context) == ["5411", "5812"]


def test_sparkov_sources_form_one_chronological_environment_with_native_tie_break():
    later = pd.DataFrame({
        "cc_num": [123], "trans_date_trans_time": ["2019-01-02 00:00:00"],
        "is_fraud": [0], "amt": [5.0], "trans_num": ["z"], "category": ["food"],
    })
    earlier_ties = pd.DataFrame({
        "cc_num": [123, 456], "trans_date_trans_time": ["2019-01-01 00:00:00"] * 2,
        "is_fraud": [0, 1], "amt": [4.0, 6.0], "trans_num": ["b", "a"],
        "category": ["food", "travel"],
    })
    combined = combine_sparkov_sources([later, earlier_ties])
    assert list(combined["trans_num"]) == ["a", "b", "z"]
    assert list(combined["cc_num"].astype(str)) == ["456", "123", "123"]
    assert "filename" not in inspect.signature(combine_sparkov_sources).parameters


def test_sparkov_filename_designations_cannot_determine_temporal_membership():
    nominal_train = pd.DataFrame({
        "cc_num": [1], "trans_date_trans_time": ["2019-01-03 00:00:00"],
        "is_fraud": [0], "amt": [1.0], "trans_num": ["c"], "category": ["x"],
        "source_artifact": ["fraudTrain.csv"],
    })
    nominal_test = pd.DataFrame({
        "cc_num": [1, 1], "trans_date_trans_time": ["2019-01-01 00:00:00", "2019-01-02 00:00:00"],
        "is_fraud": [0, 0], "amt": [1.0, 1.0], "trans_num": ["a", "b"], "category": ["x", "x"],
        "source_artifact": ["fraudTest.csv", "fraudTest.csv"],
    })
    combined = combine_sparkov_sources([nominal_train, nominal_test])
    split = make_temporal_split(combined["trans_date_trans_time"], audit_days=1, validation_days=1)
    assert combined.loc[split.audit, "source_artifact"].tolist() == ["fraudTrain.csv"]
    assert combined.loc[split.training, "source_artifact"].tolist() == ["fraudTest.csv"]


def test_required_core_field_integrity_fails_instead_of_imputing_or_dropping():
    missing = pd.DataFrame({"entity": ["a"], "time": [pd.NaT], "label": [0], "amount": [1.0], "id": ["x"]})
    with pytest.raises(ConfigurationError):
        validate_required_core_fields(missing, required_fields=["entity", "time", "label", "amount", "id"], transaction_id_field="id")
    duplicate = pd.DataFrame({"entity": ["a", "b"], "time": [1, 2], "label": [0, 0], "amount": [1, 2], "id": ["x", "x"]})
    with pytest.raises(ConfigurationError):
        validate_required_core_fields(duplicate, required_fields=list(duplicate.columns), transaction_id_field="id")


def test_training_vocabulary_controls_missing_and_unseen_categories():
    training = pd.Series(["food", "travel", None, "food"])
    vocabulary = fit_training_categorical_vocabulary(training)
    assert vocabulary == ("food", "travel")
    audit = pd.Series(["food", "new-category", None])
    assert list(apply_categorical_vocabulary(audit, vocabulary)) == ["food", UNKNOWN_TOKEN, MISSING_TOKEN]
    assert fit_training_categorical_vocabulary(training) == vocabulary
    assert "new-category" not in vocabulary


def test_manifest_freezes_fdh_not_available_context_and_ibm_primary_and_sensitivity_entities():
    manifest = load_manifest("configs/implementation_manifest.yaml")
    fdh = manifest["datasets"]["fraud_detection_handbook"]
    assert fdh["coarse_context"] == {"status": "NOT_AVAILABLE", "field": None}
    ibm = manifest["datasets"]["ibm"]
    assert ibm["entity_id_field"] == "__entity_id"
    assert ibm["primary_entity"]["source_fields"] == ["User", "Card"]
    assert ibm["supplemental_entity_sensitivity"]["entity_id_field"] == "User"
