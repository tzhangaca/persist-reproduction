import math

import pandas as pd
import pytest

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.equivalence import MODEL_SEEDS, generate_rq2_comparison_pairs
from fp_persistence.feature_stability import (
    apply_numeric_rq3_bins,
    assign_rq3_feature_groups,
    build_rq3_model_specs,
    canonical_categorical_states,
    canonical_feature_sha256,
    compute_training_feature_stability,
    eligible_training_entities,
    entity_balanced_normalized_entropy_stability,
    fit_numeric_rq3_deciles,
    rq3_group_feature_views,
)


def test_numeric_rq3_bins_are_training_only_and_handle_duplicates_and_missing():
    training = pd.Series(range(100), dtype=float, name="amount")
    bins = fit_numeric_rq3_deciles(training)
    assert len(bins.cutpoints) == 9 and not bins.zero_information
    audit_a = apply_numeric_rq3_bins(pd.Series([None, -1000, 1000], name="amount"), bins)
    audit_b = apply_numeric_rq3_bins(pd.Series([None, -1, 1], name="amount"), bins)
    assert audit_a.iloc[0] == audit_b.iloc[0] == "__MISSING__"
    assert fit_numeric_rq3_deciles(training) == bins
    tied = fit_numeric_rq3_deciles(pd.Series([0.0] * 90 + [1.0] * 10))
    assert len(tied.cutpoints) < 9
    assert fit_numeric_rq3_deciles(pd.Series([7.0] * 20)).zero_information


def test_categorical_training_states_use_missing_but_never_unknown():
    states = canonical_categorical_states(pd.Series(["a", None, "b"]))
    assert states.tolist() == ["a", "__MISSING__", "b"]
    with pytest.raises(ConfigurationError):
        canonical_categorical_states(pd.Series(["a", "__UNKNOWN__"]))


def test_rq3_entity_eligibility_requires_five_training_transactions():
    training = pd.DataFrame({"entity": ["a"] * 5 + ["b"] * 4 + ["c"] * 6})
    assert eligible_training_entities(training, entity_column="entity") == ("a", "c")


def test_stability_is_one_for_entity_constants_with_cross_entity_variation():
    entities = pd.Series(["a"] * 5 + ["b"] * 5)
    states = pd.Series(["x"] * 5 + ["y"] * 5)
    result = entity_balanced_normalized_entropy_stability(states, entities, feature_name="stable")
    assert result.stability_score == pytest.approx(1.0)


def test_stability_is_zero_when_each_entity_matches_the_global_distribution():
    entities = pd.Series(["a"] * 6 + ["b"] * 6)
    states = pd.Series((["x", "y"] * 3) + (["x", "y"] * 3))
    result = entity_balanced_normalized_entropy_stability(states, entities, feature_name="varying")
    assert result.stability_score == pytest.approx(0.0, abs=1e-12)


def test_entity_balancing_is_equal_despite_unequal_transaction_counts():
    entities = pd.Series(["large"] * 100 + ["small"] * 5)
    states = pd.Series(["x"] * 100 + ["y"] * 5)
    result = entity_balanced_normalized_entropy_stability(states, entities, feature_name="balanced")
    assert result.global_entropy == pytest.approx(math.log(2))
    assert result.stability_score == pytest.approx(1.0)


def test_complete_training_stability_uses_primary_entities_and_reports_scores():
    training = pd.DataFrame({
        "entity": ["a"] * 5 + ["b"] * 5 + ["too_short"] * 2,
        "numeric": [0, 0, 1, 1, 0, 10, 10, 11, 11, 10, 999, 999],
        "category": ["x"] * 5 + ["y"] * 5 + ["z"] * 2,
    })
    results = compute_training_feature_stability(
        training,
        entity_column="entity",
        numeric_features=["numeric"],
        categorical_features=["category"],
    )
    assert [result.feature for result in results] == ["numeric", "category"]
    assert all(result.status == "valid" for result in results)
    assert results[1].stability_score == pytest.approx(1.0)


def test_sha256_ties_and_even_odd_not_estimable_groups_are_deterministic():
    tied_names = ["f1", "f2", "f3", "f4"]
    expected = sorted(tied_names, key=canonical_feature_sha256)
    even = assign_rq3_feature_groups({name: 0.5 for name in tied_names})
    assert even.transaction_varying == tuple(expected[:2])
    assert even.relatively_entity_stable == tuple(expected[2:])
    assert even.middle_unassigned is None and even.estimable

    odd_names = tied_names + ["f5"]
    expected_odd = sorted(odd_names, key=canonical_feature_sha256)
    odd = assign_rq3_feature_groups({name: 0.5 for name in odd_names})
    assert odd.transaction_varying == tuple(expected_odd[:2])
    assert odd.middle_unassigned == expected_odd[2]
    assert odd.relatively_entity_stable == tuple(expected_odd[-2:])

    too_small = assign_rq3_feature_groups({"only": 0.4})
    assert not too_small.estimable and too_small.middle_unassigned == "only"
    assert build_rq3_model_specs(too_small) == ()


def test_rq3_views_and_models_use_only_groups_base_config_and_all_four_seeds():
    groups = assign_rq3_feature_groups({"varying": 0.1, "stable": 0.9})
    frame = pd.DataFrame({"varying": [1], "stable": [2], "median_or_full_only": [3]})
    views = rq3_group_feature_views(frame, groups)
    assert list(views["Stable-Group"].columns) == ["stable"]
    assert list(views["Varying-Group"].columns) == ["varying"]
    specs = build_rq3_model_specs(groups)
    assert len(specs) == 8
    assert {spec.configuration for spec in specs} == {"LGBM-Base"}
    assert {spec.seed for spec in specs} == set(MODEL_SEEDS)
    assert {spec.name for spec in specs} == {"Stable-Group", "Varying-Group"}


def test_rq3_does_not_expand_rq2_and_ibm_sensitivity_does_not_redefine_grouping():
    manifest = load_manifest("configs/implementation_manifest.yaml")
    assert len(generate_rq2_comparison_pairs()) == 30
    assert manifest["rq3"]["mechanism_models"]["included_in_rq2_comparison_family"] is False
    assert manifest["rq3"]["mechanism_models"]["configuration"] == "LGBM-Base"
    assert "primary_context_preserving_null" in manifest["rq3"]["mechanism_models"]["reuse_primary_pipeline"]
    assert manifest["rq3"]["reporting"]["feature_stability_table_always_reported"] is True
    assert manifest["rq3"]["reporting"]["causal_claim_permitted"] is False
    assert manifest["rq3"]["primary_entity_by_environment"]["ibm"] == "__entity_id"
    assert manifest["rq3"]["ibm_user_only_sensitivity_redefines_primary_grouping"] is False
