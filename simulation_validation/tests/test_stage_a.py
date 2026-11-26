"""Automated invariants for Stage A exact-enumeration validation."""

from __future__ import annotations

import pytest

from simulation_validation.src.stage_a import run_stage_a


@pytest.fixture(scope="module")
def result() -> dict:
    return run_stage_a(write_outputs=False)


def test_primary_exact_fixture_and_allocation_count(result):
    assert result["exact_allocation_count"] == 3375
    assert list(result["final_stratum_sizes"].values()) == [6, 6, 6]
    assert list(result["flags_per_final_stratum"].values()) == [2, 2, 2]
    assert len(set(result["entity_legitimate_exposures"].values())) > 1
    assert len(result["exact_repeat_fp_proportion_distribution"]) > 1


def test_exact_and_production_permutations_preserve_every_K_s(result):
    checks = result["validation_checks"]
    assert checks["every_exact_allocation_preserves_K_s"]
    assert checks["every_production_permutation_preserves_K_s"]


def test_production_eligibility_and_repeat_definition(result):
    assert result["validation_checks"]["eligible_entity_logic_uses_production_implementation"]
    assert result["repeat_fp_minimum_flags"] == 2
    assert result["eligible_entity_count"] == 3
    assert result["entity_legitimate_exposures"] == {"A": 5, "B": 6, "C": 7}


def test_estimable_zero_is_not_non_estimable(result):
    edge = result["edge_cases"]["A1_estimable_zero"]
    assert edge["eligible_entity_count"] > 0
    assert edge["repeat_fp_proportion"] == 0.0
    assert edge["status"] == "ESTIMABLE"


def test_zero_eligible_entities_is_explicitly_not_estimable(result):
    edge = result["edge_cases"]["A2_no_eligible_entities"]
    assert edge["eligible_entity_count"] == 0
    assert edge["repeat_fp_proportion"] is None
    assert edge["status"] == "NOT_ESTIMABLE"


def test_sparse_residual_fallback_is_the_production_result(result):
    edge = result["edge_cases"]["A3_sparse_stratum_fallback"]
    assert edge["fallback_levels_actually_used"] == [1, 2, 3]
    assert [group["final_stratum_size"] for group in edge["final_conditioning_groups"]] == [20, 20, 5]
    assert [group["K_s"] for group in edge["final_conditioning_groups"]] == [2, 2, 2]


def test_production_tie_break_at_fixed_budget_cutoff(result):
    edge = result["edge_cases"]["A4_tie_at_fixed_budget_cutoff"]
    assert edge["computed_K"] == 2
    assert edge["selected_transaction_ids"] == ["tx000", "tx005"]


def test_production_fixed_budget_boundaries_and_written_rule(result):
    edge = result["edge_cases"]["A5_fixed_budget_boundaries"]
    assert edge["production_matches_written_method_for_N_0_through_5000"]
    expected = {0: 0, 24: 0, 25: 1, 49: 1, 50: 1, 74: 1, 75: 2, 99: 2, 100: 2, 124: 2, 125: 3}
    assert {row["N_legitimate"]: row["computed_K"] for row in edge["cases"]} == expected


def test_fixed_seed_is_exactly_reproducible_and_mc_error_is_plausible(result):
    assert result["validation_checks"]["identical_seed_produces_identical_MC_output"]
    assert result["validation_checks"]["mc_mean_within_plausible_error"]
    assert abs(result["z_mc"]) <= 3.0


def test_exact_vs_mc_distribution_totals_and_support(result):
    diagnostic = result["distribution_level_diagnostic"]
    rows = diagnostic["frequency_table"]
    assert sum(row["exact_count"] for row in rows) == 3375
    assert sum(row["mc_observed_count"] for row in rows) == 2000
    exact_support = {row["repeat_fp_proportion"] for row in rows}
    mc_support = {
        row["repeat_fp_proportion"] for row in rows if row["mc_observed_count"] > 0
    }
    assert mc_support <= exact_support
    assert diagnostic["mc_support_is_subset_of_exact_support"]
    assert diagnostic["pearson_chi_square"]["scientific_hypothesis_test"] is False
    assert diagnostic["pearson_chi_square"]["affects_stage_a_pass_fail"] is False


def test_interpretation_and_overall_status(result):
    assert "not a confidence interval" in result["permutation_interval_interpretation"]
    assert "not a simulation heterogeneity parameter" in result["delta_realized_interpretation"]
    assert result["validation_status"] == "PASS"
    assert result["fixture_id"] == "stage_a_primary_three_strata_unequal_exposure_v1"
    assert result["mc_seed"] == 2026091601
    assert not any(
        value for key, value in result["stop_condition_review"].items()
        if key[:2] in {"A_", "B_", "C_", "D_", "E_", "F_"} and isinstance(value, bool)
    )
