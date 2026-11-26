import pandas as pd
import pytest

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.features import (
    ELIGIBLE_FEATURES,
    FEATURE_EXCLUSIONS,
    active_training_features,
    all_eligible_features,
    build_model_feature_view,
    canonicalize_us_zip,
    derive_common_temporal_features,
    derive_sparkov_age_years,
    detect_training_zero_information,
    validate_model_features,
)


def test_exact_environment_feature_lists_match_the_manifest():
    manifest = load_manifest("configs/implementation_manifest.yaml")
    assert ELIGIBLE_FEATURES["sparkov"] == {
        "numeric": ("amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age_years"),
        "categorical": (
            "category", "gender", "city", "state", "zip", "job",
            "event_hour", "event_day_of_week", "event_month",
        ),
    }
    assert ELIGIBLE_FEATURES["ibm"] == {
        "numeric": ("Amount",),
        "categorical": (
            "Use Chip", "Merchant City", "Merchant State", "Zip", "MCC",
            "event_hour", "event_day_of_week", "event_month",
        ),
    }
    assert ELIGIBLE_FEATURES["fraud_detection_handbook"] == {
        "numeric": ("TX_AMOUNT",),
        "categorical": ("event_hour", "event_day_of_week", "event_month"),
    }
    for environment, policy in ELIGIBLE_FEATURES.items():
        configured = manifest["datasets"][environment]["eligible_features"]
        assert tuple(configured["numeric"]) == policy["numeric"]
        assert tuple(configured["categorical"]) == policy["categorical"]
        assert tuple(manifest["datasets"][environment]["feature_exclusions"]) == FEATURE_EXCLUSIONS[environment]


def test_direct_pii_merchant_operational_and_generator_leakage_are_excluded():
    assert {"first", "last", "street", "merchant"} <= set(FEATURE_EXCLUSIONS["sparkov"])
    assert {"Merchant Name", "Errors?"} <= set(FEATURE_EXCLUSIONS["ibm"])
    assert {"TERMINAL_ID", "TX_FRAUD_SCENARIO"} <= set(FEATURE_EXCLUSIONS["fraud_detection_handbook"])
    for environment, forbidden in (
        ("sparkov", "cc_num"),
        ("ibm", "__source_row_id"),
        ("fraud_detection_handbook", "TX_FRAUD_SCENARIO"),
    ):
        with pytest.raises(ConfigurationError):
            validate_model_features(environment, [forbidden])


def test_sparkov_completed_years_age_handles_birthday_boundaries():
    index = pd.RangeIndex(3)
    dob = pd.Series(["2000-05-10", "2000-05-10", "2000-05-10"], index=index)
    events = pd.Series(pd.to_datetime(["2026-05-09", "2026-05-10", "2026-05-11"]), index=index)
    assert derive_sparkov_age_years(dob, events).tolist() == [25, 26, 26]


def test_common_temporal_features_are_deterministic_and_semantic():
    timestamps = pd.Series(pd.to_datetime(["2026-09-14 00:00", "2026-12-20 23:30"]))
    derived = derive_common_temporal_features(timestamps)
    assert derived.to_dict("list") == {
        "event_hour": [0, 23],
        "event_day_of_week": [0, 6],
        "event_month": [9, 12],
    }


def test_zip_canonicalization_zero_pads_and_preserves_missing():
    result = canonicalize_us_zip(pd.Series([98101, 2138, 2138.0, None], name="Zip"))
    assert result.iloc[:3].tolist() == ["98101", "02138", "02138"]
    assert pd.isna(result.iloc[3])
    with pytest.raises(ConfigurationError):
        canonicalize_us_zip(pd.Series(["21A38"]))
    with pytest.raises(ConfigurationError):
        canonicalize_us_zip(pd.Series([2138.5]))


def test_model_view_allows_only_the_exact_frozen_policy():
    features = all_eligible_features("fraud_detection_handbook")
    frame = pd.DataFrame({feature: [1] for feature in features} | {"TX_FRAUD": [0]})
    view = build_model_feature_view(frame, environment="fraud_detection_handbook")
    assert tuple(view.columns) == features
    with pytest.raises(ConfigurationError):
        build_model_feature_view(frame, environment="fraud_detection_handbook", active_features=["TX_FRAUD"])
    with pytest.raises(ConfigurationError):
        validate_model_features("ibm", ["Amount", "made_up_feature"])


def test_training_zero_information_is_training_only_and_audit_cannot_restore_it():
    training = pd.DataFrame({"constant": [1, 1, 1], "empty": [None, None, None], "varying": [1, 2, 1]})
    audit = pd.DataFrame({"constant": [1, 2], "empty": ["x", "y"], "varying": [3, 4]})
    features = ("constant", "empty", "varying")
    assert detect_training_zero_information(training, features) == ("constant", "empty")
    assert active_training_features(training, features) == ("varying",)
    assert audit["constant"].nunique() > 1 and audit["empty"].notna().all()
    assert active_training_features(training, features) == ("varying",)
