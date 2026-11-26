"""Public API for the false-positive persistence audit."""

from .audit_api import AuditPersistenceResult, audit_persistence, demo
from .bootstrap import paired_entity_bootstrap_difference
from .diagnostics import compute_alert_churn, compute_alert_set_overlap
from .equivalence import generate_rq2_comparison_pairs
from .feature_stability import (
    apply_numeric_rq3_bins,
    assign_rq3_feature_groups,
    build_rq3_model_specs,
    canonical_categorical_states,
    compute_training_feature_stability,
    eligible_training_entities,
    entity_balanced_normalized_entropy_stability,
    fit_numeric_rq3_deciles,
    rq3_group_feature_views,
)
from .features import (
    active_training_features,
    all_eligible_features,
    build_model_feature_view,
    canonicalize_us_zip,
    derive_common_temporal_features,
    derive_sparkov_age_years,
    detect_training_zero_information,
    validate_model_features,
)
from .null_reference import (
    apply_amount_bins,
    build_context_strata,
    fit_training_amount_bins,
    harmonized_no_coarse_context_hierarchy,
    primary_context_hierarchy,
    simulate_context_reference,
)
from .operating_point import select_exact_legitimate_fraction
from .persistence import compute_persistence_summary, compute_repeat_fp_by_entity
from .temporal import make_temporal_split
from .validation import validate_manifest, validate_no_identifier_features

__all__ = [
    "AuditPersistenceResult", "active_training_features", "all_eligible_features", "apply_amount_bins",
    "apply_numeric_rq3_bins", "assign_rq3_feature_groups",
    "build_context_strata", "build_model_feature_view", "build_rq3_model_specs",
    "canonical_categorical_states", "canonicalize_us_zip", "compute_alert_churn",
    "compute_alert_set_overlap", "compute_persistence_summary",
    "compute_repeat_fp_by_entity", "compute_training_feature_stability",
    "derive_common_temporal_features", "derive_sparkov_age_years",
    "detect_training_zero_information", "eligible_training_entities",
    "entity_balanced_normalized_entropy_stability", "fit_numeric_rq3_deciles",
    "fit_training_amount_bins", "generate_rq2_comparison_pairs",
    "audit_persistence", "demo", "harmonized_no_coarse_context_hierarchy", "make_temporal_split",
    "paired_entity_bootstrap_difference", "select_exact_legitimate_fraction",
    "primary_context_hierarchy", "rq3_group_feature_views",
    "simulate_context_reference", "validate_manifest", "validate_model_features",
    "validate_no_identifier_features",
]
