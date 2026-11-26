import inspect

from fp_persistence.config import load_manifest
from fp_persistence.equivalence import MODEL_CONFIGURATIONS, MODEL_SEEDS, generate_rq2_comparison_pairs


def test_frozen_rq2_family_has_18_within_configuration_pairs():
    pairs = generate_rq2_comparison_pairs()
    within = [pair for pair in pairs if pair.comparison_type == "within_configuration_seed"]
    assert len(within) == 18
    assert {pair.left.configuration for pair in within} == set(MODEL_CONFIGURATIONS)
    assert all(pair.left.configuration == pair.right.configuration for pair in within)
    assert all(pair.left.seed != pair.right.seed for pair in within)
    assert all(pair.left.seed in MODEL_SEEDS and pair.right.seed in MODEL_SEEDS for pair in within)


def test_frozen_rq2_family_has_12_between_configuration_same_seed_pairs():
    pairs = generate_rq2_comparison_pairs()
    between = [pair for pair in pairs if pair.comparison_type == "between_configuration_same_seed"]
    assert len(between) == 12
    assert all(pair.left.configuration != pair.right.configuration for pair in between)
    assert all(pair.left.seed == pair.right.seed for pair in between)


def test_frozen_rq2_family_is_deterministic_unique_and_performance_independent():
    first = generate_rq2_comparison_pairs()
    second = generate_rq2_comparison_pairs()
    assert first == second
    assert len(first) == len(set(first)) == 30
    assert not inspect.signature(generate_rq2_comparison_pairs).parameters
    prohibited = {"pr_auc", "roc_auc", "persistence", "performance", "score", "threshold"}
    assert prohibited.isdisjoint(inspect.signature(generate_rq2_comparison_pairs).parameters)


def test_manifest_freezes_all_pair_counts_and_reporting_discipline():
    family = load_manifest("configs/implementation_manifest.yaml")["equivalence"]["comparison_family"]
    assert family["within_configuration"]["total_comparisons"] == 18
    assert family["between_configuration"]["total_comparisons"] == 12
    assert family["total_comparisons"] == 30
    assert family["performance_based_pair_selection"] == "prohibited"
    assert family["reporting"]["report_every_comparison"] is True
    assert family["reporting"]["familywise_error_control_claimed"] is False
