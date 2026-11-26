"""Scientific-constant, readiness, and identifier-leakage validation."""

from collections.abc import Sequence
from typing import Any

from .config import ConfigurationError
from .equivalence import generate_rq2_comparison_pairs
from .features import ELIGIBLE_FEATURES, FEATURE_EXCLUSIONS
from .schema import ManifestResult

FROZEN_HASH = "63038e6e41cb26ecbdd831f1e720ced1426c075f6c6dd5dfe0c7d7e300a25c71"
FROZEN_VALUES: dict[str, Any] = {
    "study.preregistration_sha256": FROZEN_HASH,
    "access_provenance.preregistration_frozen_before_confirmation_access": True,
    "access_provenance.schema_inspected": True,
    "access_provenance.outcome_analysis_started": False,
    "datasets.sparkov.status": "READY",
    "datasets.fraud_detection_handbook.status": "READY",
    "datasets.ibm.status": "READY",
    "temporal_design.audit_days": 31,
    "temporal_design.validation_days": 31,
    "temporal_design.training_rule": "all_observations_before_validation",
    "population.primary_legitimate_exposure_min": 5,
    "population.primary_legitimate_exposure_max": 19,
    "population.sensitivity_strata": [[2, 4], [20, None]],
    "operating_point.primary.type": "exact_legitimate_fraction",
    "operating_point.primary.fraction": 0.02,
    "operating_point.primary.exact_budget_k_rounding": "nearest_integer_half_up",
    "operating_point.primary.deterministic_tie_break_required": True,
    "repeat_fp.minimum_false_positives": 2,
    "null_reference.minimum_stratum_size": 20,
    "null_reference.semantic_context.amount_bin.source": "training_legitimate_only",
    "null_reference.semantic_context.amount_bin.definition": "empirical_quintiles",
    "null_reference.semantic_context.amount_bin.target_bins": 5,
    "null_reference.semantic_context.amount_bin.quantile_probabilities": [0.2, 0.4, 0.6, 0.8],
    "null_reference.hierarchical_fallback_order.strategy": "residual_partition",
    "null_reference.hierarchical_fallback_order.when_coarse_context_available": [
        ["calendar_day", "six_hour_block", "amount_bin", "coarse_context"],
        ["calendar_day", "six_hour_block", "amount_bin"], ["calendar_day", "six_hour_block"], ["calendar_day"],
    ],
    "null_reference.hierarchical_fallback_order.when_coarse_context_not_available": [
        ["calendar_day", "six_hour_block", "amount_bin"], ["calendar_day", "six_hour_block"], ["calendar_day"],
    ],
    "null_reference.final_fallback": "calendar_day",
    "null_reference.primary_hierarchy_by_environment.sparkov": [
        ["calendar_day", "six_hour_block", "amount_bin", "coarse_context"],
        ["calendar_day", "six_hour_block", "amount_bin"], ["calendar_day", "six_hour_block"], ["calendar_day"],
    ],
    "null_reference.primary_hierarchy_by_environment.ibm": [
        ["calendar_day", "six_hour_block", "amount_bin", "coarse_context"],
        ["calendar_day", "six_hour_block", "amount_bin"], ["calendar_day", "six_hour_block"], ["calendar_day"],
    ],
    "null_reference.primary_hierarchy_by_environment.fraud_detection_handbook": [
        ["calendar_day", "six_hour_block", "amount_bin"], ["calendar_day", "six_hour_block"], ["calendar_day"],
    ],
    "null_reference.supplemental_harmonized_no_coarse.status": "pre_outcome_supplemental",
    "null_reference.supplemental_harmonized_no_coarse.environments": ["sparkov", "ibm"],
    "null_reference.supplemental_harmonized_no_coarse.hierarchy": [
        ["calendar_day", "six_hour_block", "amount_bin"], ["calendar_day", "six_hour_block"], ["calendar_day"],
    ],
    "null_reference.supplemental_harmonized_no_coarse.primary_preregistered_null_unchanged": True,
    "null_reference.supplemental_harmonized_no_coarse.cross_environment_primary_absolute_effects_directly_commensurable": False,
    "null_reference.supplemental_harmonized_no_coarse.pooled_confirmatory_inference": False,
    "null_reference.permutation_replicates": 2000,
    "null_reference.rng_seed": 2026091601,
    "bootstrap.replicates": 2000,
    "bootstrap.rng_seed": 2026091602,
    "bootstrap.resampling_unit": "entity",
    "bootstrap.pairing": "paired",
    "equivalence.primary_margin_pp": 0.82,
    "equivalence.sensitivity_margins_pp": [0.5, 0.75, 1.0],
    "equivalence.ci_level": 0.9,
    "equivalence.comparison_family.status": "frozen_pre_outcome",
    "equivalence.comparison_family.configurations": ["LGBM-Base", "LGBM-Small", "LGBM-Large"],
    "equivalence.comparison_family.seeds": [20260916, 101, 202, 303],
    "equivalence.comparison_family.within_configuration": {
        "rule": "every_unordered_seed_pair", "comparisons_per_configuration": 6, "total_comparisons": 18,
    },
    "equivalence.comparison_family.between_configuration": {
        "configuration_pairs": [
            ["LGBM-Base", "LGBM-Small"], ["LGBM-Base", "LGBM-Large"], ["LGBM-Small", "LGBM-Large"],
        ],
        "seed_pairing": "same_seed", "comparisons_per_configuration_pair": 4, "total_comparisons": 12,
    },
    "equivalence.comparison_family.total_comparisons": 30,
    "equivalence.comparison_family.performance_based_pair_selection": "prohibited",
    "equivalence.comparison_family.reporting": {
        "report_every_comparison": True,
        "paired_difference_and_unadjusted_90_percent_ci": True,
        "primary_margin_assessment": True,
        "sensitivity_margin_assessments": True,
        "equivalence_count_is_hypothesis_test": False,
        "familywise_error_control_claimed": False,
    },
    "model_seeds": [20260916, 101, 202, 303],
    "remaining_preanalysis_decisions.rq2_equivalence_comparison_set": "frozen_30_prespecified_pairs",
    "core_field_integrity.missing_or_parse_failure": "fail_before_confirmation_analysis",
    "core_field_integrity.required_roles": ["entity_id", "timestamp", "label", "amount", "transaction_id"],
    "core_field_integrity.silently_impute": False,
    "core_field_integrity.silently_drop_malformed_rows": False,
    "core_field_integrity.invent_replacement_identifier": False,
    "noncore_missing_values.numeric": "preserve_for_lightgbm_native_handling",
    "noncore_missing_values.categorical_vocabulary_source": "training_only",
    "noncore_missing_values.categorical_missing_token": "__MISSING__",
    "noncore_missing_values.categorical_unknown_token": "__UNKNOWN__",
    "noncore_missing_values.expand_vocabulary_from_validation_or_audit": False,
    "noncore_missing_values.documented_semantic_blanks_require_field_review": True,
    "predictive_feature_policy.allowed_semantics": [
        "transaction_attributes", "contextual_attributes", "geographic_context",
        "stable_non_identifier_profile_attributes",
    ],
    "predictive_feature_policy.prohibited_semantics": [
        "target_labels", "entity_identifiers", "transaction_or_event_identifiers", "raw_source_row_identifiers",
        "direct_personal_names", "exact_street_address_identifiers", "merchant_or_terminal_identity_fields",
        "fraud_scenario_bookkeeping", "redundant_raw_timestamp_bookkeeping",
        "indefensible_post_event_operational_outcomes",
    ],
    "predictive_feature_policy.same_eligible_set_across_primary_capacity_configurations": True,
    "predictive_feature_policy.performance_based_addition_or_removal": "prohibited",
    "predictive_feature_policy.common_temporal_features": {
        "source": "frozen_canonical_event_timestamp",
        "raw_timestamp_predictive_use": "prohibited",
        "features": {
            "event_hour": {"type": "categorical", "definition": "integer_0_to_23"},
            "event_day_of_week": {"type": "categorical", "definition": "integer_0_to_6_monday_zero"},
            "event_month": {"type": "categorical", "definition": "integer_1_to_12"},
        },
    },
    "predictive_feature_policy.postal_code": {
        "semantic_type": "categorical",
        "nonmissing_integer_like_format": "five_character_zero_padded_string",
        "missing": "preserve_then_map_to___MISSING__",
        "malformed": "integrity_error",
    },
    "predictive_feature_policy.training_zero_information": {
        "source": "training_only",
        "conditions": ["no_observed_nonmissing_values", "exactly_one_effective_state"],
        "disposition": "omit_from_predictive_fitting_and_record_in_run_metadata",
        "validation_or_audit_may_restore_or_remove": False,
    },
    "rq3.primary_entity_by_environment": {
        "sparkov": "cc_num", "ibm": "__entity_id", "fraud_detection_handbook": "CUSTOMER_ID",
    },
    "rq3.ibm_user_only_sensitivity_redefines_primary_grouping": False,
    "rq3.stability": {
        "data_source": "training_only",
        "minimum_training_transactions_per_entity": 5,
        "label_used": False,
        "categorical_states": {
            "representation": "training_frozen_canonical", "missing_state": "__MISSING__",
            "unknown_state_allowed_in_training": False,
        },
        "numeric_states": {
            "purpose": "rq3_stability_only_not_model_input_or_null_amount_bin",
            "quantile_probabilities": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "duplicate_cutpoints": "drop_deterministically", "outer_bounds": "infinite",
            "missing_state": "__MISSING__",
        },
        "entity_weighting": "equal",
        "formula": "one_minus_mean_entity_entropy_divided_by_entity_balanced_global_entropy",
        "global_entropy_zero": "training_zero_information_and_unranked",
        "floating_point_clamp": "negligible_excursions_only",
    },
    "rq3.grouping": {
        "order": "ascending_stability",
        "tie_break": "ascending_sha256_of_canonical_feature_name",
        "group_size": "floor_valid_feature_count_divided_by_2",
        "low_group_label": "transaction_varying",
        "high_group_label": "relatively_entity_stable",
        "odd_feature_count": "median_unassigned",
        "fewer_than_two_valid_features": "not_estimable",
    },
    "rq3.mechanism_models": {
        "names": ["Stable-Group", "Varying-Group"],
        "configuration": "LGBM-Base",
        "seeds": [20260916, 101, 202, 303],
        "separately_tuned": False,
        "seed_selected_by_performance": False,
        "stable_model_features": "relatively_entity_stable",
        "varying_model_features": "transaction_varying",
        "reuse_primary_pipeline": [
            "temporal_split", "training_only_preprocessing", "validation_early_stopping",
            "exact_top_2_percent_legitimate_audit_operating_point", "persistence_estimand",
            "primary_context_preserving_null", "permutation_implementation",
        ],
        "included_in_rq2_comparison_family": False,
    },
    "rq3.reporting": {
        "per_environment_per_seed_models": [
            "Full LGBM-Base", "Stable-Group LGBM-Base", "Varying-Group LGBM-Base",
        ],
        "minimum_outputs": [
            "PR-AUC", "ROC-AUC", "exact_budget_persistence_excess", "observed_expected_persistence",
            "excess_repeated_fp_entity_count", "selected_feature_count", "feature_names",
            "feature_stability_scores",
        ],
        "group_persistence_excess_seed_summary": ["mean", "sd", "range"],
        "feature_stability_table_always_reported": True,
        "may_determine_rq1_or_rq2_retention": False,
        "causal_claim_permitted": False,
    },
    "rq3.interpretation": "descriptive_mechanism_evidence_or_association_not_causal",
    "remaining_preanalysis_decisions.rq3_feature_stability_grouping": "frozen_training_only_entity_balanced_normalized_entropy_v1",
    "datasets.sparkov.source_artifacts": [
        {"name": "fraudTrain.csv", "sha256": "fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d"},
        {"name": "fraudTest.csv", "sha256": "12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0"},
    ],
    "datasets.sparkov.entity_id_field": "cc_num",
    "datasets.sparkov.timestamp_field": "trans_date_trans_time",
    "datasets.sparkov.label_field": "is_fraud",
    "datasets.sparkov.amount_field": "amt",
    "datasets.sparkov.transaction_id_field": "trans_num",
    "datasets.sparkov.coarse_context.status": "AVAILABLE",
    "datasets.sparkov.coarse_context.field": "category",
    "datasets.sparkov.source_files_form_one_environment": True,
    "datasets.sparkov.source_filenames_define_scientific_split": False,
    "datasets.sparkov.parsing.timestamp": {"format": "%Y-%m-%d %H:%M:%S", "auto_detection": False},
    "datasets.sparkov.parsing.entity_id.semantic_type": "string_like",
    "datasets.sparkov.parsing.transaction_id.type": "native_deterministic_event_id",
    "datasets.sparkov.parsing.exported_row_index": {"field": "", "disposition": "exclude_non_scientific_artifact"},
    "datasets.sparkov.parsing.ordering": ["trans_date_trans_time", "trans_num"],
    "datasets.sparkov.required_core_fields": ["cc_num", "trans_date_trans_time", "is_fraud", "amt", "trans_num"],
    "datasets.sparkov.missing_data_rules": "inherit_frozen_core_and_noncore_rules",
    "datasets.sparkov.required_feature_exclusions": ["", "cc_num", "trans_num", "is_fraud"],
    "datasets.sparkov.derived_features": {
        "age_years": {
            "sources": ["dob", "trans_date_trans_time"],
            "definition": "completed_calendar_years_at_event_date",
        },
        "temporal": "inherit_common_temporal_features",
        "zip": "inherit_frozen_postal_code_rule",
    },
    "datasets.fraud_detection_handbook.generator.implementation_source": "https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook",
    "datasets.fraud_detection_handbook.generator.generator_version": "81cf7d1714bb7b2f5b496407d9055d91dc68dc25",
    "datasets.fraud_detection_handbook.generator.generator_source_path": "Chapter_3_GettingStarted/SimulatedDataset.ipynb",
    "datasets.fraud_detection_handbook.generator.generator_source_sha256": "3906c03740e37ecf1606f548fa937a2e8664127f76a54edad43d1bd64e9a731b",
    "datasets.fraud_detection_handbook.generator.generator_seed.mode": "source_fixed_internal_rng_scheme",
    "datasets.fraud_detection_handbook.generator.generator_seed.customer_profile_numpy_seed": 0,
    "datasets.fraud_detection_handbook.generator.generator_seed.terminal_profile_numpy_seed": 1,
    "datasets.fraud_detection_handbook.generator.generator_seed.base_transactions.numpy_seed": "integer_CUSTOMER_ID",
    "datasets.fraud_detection_handbook.generator.generator_seed.base_transactions.python_random_seed": "integer_CUSTOMER_ID",
    "datasets.fraud_detection_handbook.generator.generator_seed.fraud_scenarios.pandas_random_state": "simulated_day",
    "datasets.fraud_detection_handbook.generator.generator_seed.fraud_scenarios.python_random_seed": "simulated_day_where_specified",
    "datasets.fraud_detection_handbook.generator.generator_seed.external_top_level_seed": "not_applicable",
    "datasets.fraud_detection_handbook.generator.generator_parameters": {
        "n_customers": 5000, "n_terminals": 10000, "nb_days": 183,
        "start_date": "2018-04-01", "r": 5,
    },
    "datasets.fraud_detection_handbook.generator.pilot_generation_permitted_before_freeze": False,
    "datasets.fraud_detection_handbook.generator.generated_data_path": "data/generated/fdh/fdh_confirmation.csv",
    "datasets.fraud_detection_handbook.generator.generated_metadata_path": "data/generated/fdh/fdh_confirmation_metadata.json",
    "datasets.fraud_detection_handbook.generator.generated_data_hash": "4f04feb3195e896df50f5047020dfbc54592345ed3bf4f064f2e9d6ca2e6153e",
    "datasets.fraud_detection_handbook.generator.generation_timestamp": "2026-09-17T06:41:55.162685+00:00",
    "datasets.fraud_detection_handbook.generator.generation_state": "generated_and_hashed",
    "datasets.fraud_detection_handbook.generator.serialization_contract": {
        "encoding": "UTF-8",
        "index": False,
        "line_terminator": "\\n",
        "datetime_format": "%Y-%m-%d %H:%M:%S",
        "integer_fields": "base-10 integers without decimal suffix",
        "TX_AMOUNT": "fixed two-decimal source monetary precision",
        "locale_dependent_formatting": False,
    },
    "datasets.fraud_detection_handbook.generator.generation_runtime_versions": {
        "python": "3.10.19", "numpy": "2.2.5", "pandas": "2.3.3",
    },
    "datasets.fraud_detection_handbook.entity_id_field": "CUSTOMER_ID",
    "datasets.fraud_detection_handbook.timestamp_field": "TX_DATETIME",
    "datasets.fraud_detection_handbook.label_field": "TX_FRAUD",
    "datasets.fraud_detection_handbook.amount_field": "TX_AMOUNT",
    "datasets.fraud_detection_handbook.transaction_id_field": "TRANSACTION_ID",
    "datasets.fraud_detection_handbook.coarse_context.status": "NOT_AVAILABLE",
    "datasets.fraud_detection_handbook.coarse_context.field": None,
    "datasets.fraud_detection_handbook.generator_configuration_rationale": "published_large_example_provides_31_audit_31_validation_121_training_days_without_outcome_or_exposure_tuning",
    "datasets.fraud_detection_handbook.required_core_fields": ["CUSTOMER_ID", "TX_DATETIME", "TX_FRAUD", "TX_AMOUNT", "TRANSACTION_ID"],
    "datasets.fraud_detection_handbook.missing_data_rules": "inherit_frozen_core_and_noncore_rules",
    "datasets.fraud_detection_handbook.required_feature_exclusions": ["CUSTOMER_ID", "TRANSACTION_ID", "TX_FRAUD", "TX_FRAUD_SCENARIO"],
    "datasets.fraud_detection_handbook.derived_features.temporal": "inherit_common_temporal_features",
    "datasets.ibm.source_artifacts.archive": {
        "path": "data/raw/ibm/transactions.tgz",
        "sha256": "e9f589a0958f40d60f81b1a2e8428db86e00c05755caf44fb055827976c0efa2",
    },
    "datasets.ibm.source_artifacts.extracted_csv": {
        "path": "data/raw/ibm/card_transaction.v1.csv",
        "sha256": "68c438319cf27614d5564b7b520814036f0d7e087b3a17d8c15081848e0f02de",
    },
    "datasets.ibm.entity_id_field": "__entity_id",
    "datasets.ibm.timestamp_field": "__event_timestamp",
    "datasets.ibm.label_field": "Is Fraud?",
    "datasets.ibm.amount_field": "Amount",
    "datasets.ibm.transaction_id_field": "__source_row_id",
    "datasets.ibm.coarse_context.status": "AVAILABLE",
    "datasets.ibm.coarse_context.field": "MCC",
    "datasets.ibm.coarse_context.semantic_type": "categorical",
    "datasets.ibm.primary_entity": {
        "source_fields": ["User", "Card"],
        "representation": "native_structured_tuple_of_validated_integer_identifiers",
        "ordered_pair": True,
        "semantic_level": "payment_instrument",
    },
    "datasets.ibm.entity_choice_rationale": "payment_instrument_pair_aligns_with_repeated_card_screening_and_cross_environment_card_like_semantics_without_exposure_inspection",
    "datasets.ibm.supplemental_entity_sensitivity": {
        "name": "IBM User-only entity sensitivity",
        "status": "pre_outcome_supplemental_entity_definition_sensitivity",
        "entity_id_field": "User",
        "may_redefine_primary_entity": False,
        "exposure_distribution_inspection_before_execution": "prohibited",
    },
    "datasets.ibm.parsing.entity_id": {
        "source_fields": ["User", "Card"],
        "validation": "strict_integer_identifiers",
        "output_field": "__entity_id",
        "encoding": "native_ordered_tuple",
    },
    "datasets.ibm.parsing.timestamp": {
        "source_fields": ["Year", "Month", "Day", "Time"],
        "output_field": "__event_timestamp",
        "format": "%Y-%m-%d %H:%M",
        "auto_detection": False,
    },
    "datasets.ibm.parsing.amount": {
        "strip_prefix": "$", "conversion": "strict_numeric", "parse_failure": "integrity_error",
    },
    "datasets.ibm.parsing.transaction_id": {
        "field": "__source_row_id",
        "rule": "zero_based_physical_data_row_position_after_header",
        "assign_before": ["sorting", "filtering", "preprocessing", "temporal_splitting", "model_work"],
    },
    "datasets.ibm.required_core_fields": [
        "User", "Card", "__entity_id", "Year", "Month", "Day", "Time", "Is Fraud?", "Amount", "__source_row_id",
    ],
    "datasets.ibm.missing_data_rules": "inherit_frozen_core_and_noncore_rules",
    "datasets.ibm.required_feature_exclusions": ["User", "Card", "__entity_id", "__source_row_id", "Is Fraud?"],
    "datasets.ibm.derived_features": {
        "temporal": "inherit_common_temporal_features", "Zip": "inherit_frozen_postal_code_rule",
    },
}
FROZEN_MODELS = {
    "LGBM-Base": (0.07, 31, 80, 0.90, 0.85, 1),
    "LGBM-Small": (0.07, 15, 160, 0.90, 0.85, 1),
    "LGBM-Large": (0.07, 63, 40, 0.90, 0.85, 1),
}


def _at(mapping: dict[str, Any], path: str) -> Any:
    current: Any = mapping
    for component in path.split("."):
        if not isinstance(current, dict) or component not in current:
            return object()
        current = current[component]
    return current


def validate_no_identifier_features(features: Sequence[str], identifier_fields: Sequence[str]) -> None:
    """Reject entity and deterministic event identifiers from model features."""
    overlap = set(features).intersection(identifier_fields)
    if overlap:
        raise ConfigurationError(f"Identifier features are prohibited: {sorted(overlap)}")


def validate_manifest(manifest: dict[str, Any], *, require_ready: bool = False) -> ManifestResult:
    """Check frozen values and report unresolved dataset decisions."""
    errors = [f"Frozen constant mismatch: {path}" for path, expected in FROZEN_VALUES.items() if _at(manifest, path) != expected]
    comparison_pairs = generate_rq2_comparison_pairs()
    if len(comparison_pairs) != 30 or len(set(comparison_pairs)) != 30:
        errors.append("Frozen RQ2 comparison generator must produce exactly 30 unique pairs")
    for environment, policy in ELIGIBLE_FEATURES.items():
        for feature_type in ("numeric", "categorical"):
            raw = _at(manifest, f"datasets.{environment}.eligible_features.{feature_type}")
            actual = tuple(raw) if isinstance(raw, (list, tuple)) else ()
            if actual != policy[feature_type]:
                errors.append(f"Frozen eligible feature mismatch: {environment}.{feature_type}")
        raw_exclusions = _at(manifest, f"datasets.{environment}.feature_exclusions")
        actual_exclusions = tuple(raw_exclusions) if isinstance(raw_exclusions, (list, tuple)) else ()
        if actual_exclusions != FEATURE_EXCLUSIONS[environment]:
            errors.append(f"Frozen feature exclusion mismatch: {environment}")
    keys = ("learning_rate", "num_leaves", "min_data_in_leaf", "feature_fraction", "bagging_fraction", "bagging_freq")
    for model, expected in FROZEN_MODELS.items():
        actual = tuple(_at(manifest, f"models.{model}.{key}") for key in keys)
        if actual != expected:
            errors.append(f"Frozen model mismatch: {model}")
    unresolved: list[str] = []
    for path in ("remaining_preanalysis_decisions.rq2_equivalence_comparison_set", "remaining_preanalysis_decisions.rq3_feature_stability_grouping"):
        if _at(manifest, path) in (None, "UNSET"):
            unresolved.append(path)
    readiness: dict[str, bool] = {}
    for environment in ("sparkov", "fraud_detection_handbook", "ibm"):
        dataset = manifest.get("datasets", {}).get(environment, {})
        before = len(unresolved)
        for field in ("status", "entity_id_field", "timestamp_field", "label_field", "amount_field", "transaction_id_field", "missing_data_rules", "feature_exclusions"):
            if dataset.get(field) in (None, "UNSET"):
                unresolved.append(f"datasets.{environment}.{field}")
        context = dataset.get("coarse_context", {})
        context_status, context_field = context.get("status"), context.get("field")
        if context_status == "UNSET":
            unresolved.append(f"datasets.{environment}.coarse_context.status")
        elif context_status == "AVAILABLE" and context_field in (None, "UNSET"):
            errors.append(f"datasets.{environment}.coarse_context AVAILABLE requires a field")
        elif context_status == "NOT_AVAILABLE" and context_field is not None:
            errors.append(f"datasets.{environment}.coarse_context NOT_AVAILABLE requires null field")
        elif context_status not in ("AVAILABLE", "NOT_AVAILABLE", "UNSET"):
            errors.append(f"datasets.{environment}.coarse_context.status is invalid")
        if environment == "fraud_detection_handbook":
            generator = dataset.get("generator", {})
            for field in ("implementation_source", "generator_version", "generator_seed", "generator_parameters"):
                if generator.get(field) in (None, "UNSET"):
                    unresolved.append(f"datasets.{environment}.generator.{field}")
            if generator.get("generated_data_hash") in (None, "UNSET"):
                unresolved.append(f"datasets.{environment}.generator.generated_data_hash")
        readiness[environment] = len(unresolved) == before and not any(f"datasets.{environment}." in error for error in errors)
    result = ManifestResult(not errors, readiness, tuple(errors), tuple(dict.fromkeys(unresolved)))
    if require_ready and not result.ready:
        reasons = "; ".join((*result.errors, *(f"UNSET: {path}" for path in result.unresolved)))
        raise ConfigurationError(f"Confirmation blocked: {reasons}")
    return result
