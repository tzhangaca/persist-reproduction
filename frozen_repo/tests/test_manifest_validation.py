from copy import deepcopy
from pathlib import Path

from fp_persistence.config import load_manifest
from fp_persistence.validation import validate_manifest

ROOT = Path(__file__).resolve().parents[1]


def manifest():
    config = load_manifest(ROOT / "configs" / "implementation_manifest.yaml")
    # Manifest validation is the frozen pre-outcome readiness gate. Phase 2
    # changes only this provenance flag before execution.
    config["access_provenance"]["outcome_analysis_started"] = False
    return config


def test_audited_manifest_is_valid_and_all_environments_are_ready():
    result = validate_manifest(manifest())
    assert result.constants_valid
    assert all(result.readiness.values())
    assert "datasets.fraud_detection_handbook.generator.generated_data_hash" not in result.unresolved


def test_context_semantics_schema_true_and_readiness():
    config = manifest()
    config["access_provenance"]["schema_inspected"] = True
    config["access_provenance"]["schema_inspection_date"] = "2026-09-17"
    result = validate_manifest(config)
    assert result.ready
    invalid = deepcopy(config)
    invalid["datasets"]["sparkov"]["coarse_context"] = {"status": "AVAILABLE", "field": None}
    assert any("AVAILABLE requires" in error for error in validate_manifest(invalid).errors)


def test_fdh_source_fixed_rng_is_structured_without_scalar_seed():
    config = manifest()
    seed = config["datasets"]["fraud_detection_handbook"]["generator"]["generator_seed"]
    assert seed["mode"] == "source_fixed_internal_rng_scheme"
    assert seed["customer_profile_numpy_seed"] == 0
    assert seed["terminal_profile_numpy_seed"] == 1
    assert seed["base_transactions"] == {
        "numpy_seed": "integer_CUSTOMER_ID",
        "python_random_seed": "integer_CUSTOMER_ID",
    }
    assert seed["fraud_scenarios"] == {
        "pandas_random_state": "simulated_day",
        "python_random_seed": "simulated_day_where_specified",
    }
    assert seed["external_top_level_seed"] == "not_applicable"
    assert validate_manifest(config).constants_valid
    drifted = deepcopy(config)
    drifted["datasets"]["fraud_detection_handbook"]["generator"]["generator_seed"]["fraud_scenarios"]["pandas_random_state"] = 99
    assert not validate_manifest(drifted).constants_valid


def test_fdh_published_configuration_and_generated_provenance_validate():
    config = manifest()
    generator = config["datasets"]["fraud_detection_handbook"]["generator"]
    assert generator["generator_parameters"] == {
        "n_customers": 5000,
        "n_terminals": 10000,
        "nb_days": 183,
        "start_date": "2018-04-01",
        "r": 5,
    }
    assert generator["pilot_generation_permitted_before_freeze"] is False
    assert generator["generation_state"] == "generated_and_hashed"
    assert generator["generated_data_hash"] == "4f04feb3195e896df50f5047020dfbc54592345ed3bf4f064f2e9d6ca2e6153e"
    assert generator["generated_data_path"] == "data/generated/fdh/fdh_confirmation.csv"
    assert validate_manifest(config).constants_valid


def test_scientific_constant_drift_is_rejected():
    config = manifest()
    config["bootstrap"]["replicates"] = 1999
    result = validate_manifest(config)
    assert not result.constants_valid
    assert any("bootstrap.replicates" in error for error in result.errors)
