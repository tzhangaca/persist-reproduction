"""Stage N0 analytical conditional-mean oracle tests."""

from __future__ import annotations

import json

import pytest

from simulation_validation.src.stage_n0 import (
    STAGE_A_RESULTS_PATH,
    build_stage_n0_result,
    zero_one_probabilities,
)


TOLERANCE = 1e-12


@pytest.fixture(scope="module")
def result() -> dict:
    return build_stage_n0_result()


def test_stage_a_primary_fixture_is_reused_unchanged(result):
    stage_a = json.loads(STAGE_A_RESULTS_PATH.read_text())
    assert result["fixture_id"] == "stage_a_primary_three_strata_unequal_exposure_v1"
    assert result["stage_a_exact_allocation_count"] == stage_a["exact_allocation_count"] == 3375
    assert result["final_stratum_sizes"] == stage_a["final_stratum_sizes"]
    assert result["K_s"] == stage_a["flags_per_final_stratum"]
    assert result["eligible_entity_count"] == stage_a["eligible_entity_count"] == 3


def test_analytical_mean_matches_stage_a_exact_enumeration(result):
    assert result["validation_tolerance"] == TOLERANCE
    assert result["absolute_error"] <= TOLERANCE
    assert result["analytical_mu_cond"] == pytest.approx(
        result["stage_a_exact_reference_mean"], abs=TOLERANCE,
    )
    assert result["validation_status"] == "PASS"


def test_every_entity_probability_is_in_unit_interval(result):
    for entity in result["entity_probabilities"]:
        for field in ("prob_zero_i", "prob_one_i", "prob_repeat_i"):
            assert 0.0 <= entity[field] <= 1.0
        for stratum in entity["per_stratum_probabilities"]:
            assert 0.0 <= stratum["p0_is"] <= 1.0
            assert 0.0 <= stratum["p1_is"] <= 1.0


def test_every_entity_probability_mass_sums_to_one(result):
    for entity in result["entity_probabilities"]:
        total = entity["prob_zero_i"] + entity["prob_one_i"] + entity["prob_repeat_i"]
        assert total == pytest.approx(1.0, abs=TOLERANCE)
        assert entity["probability_sum"] == pytest.approx(1.0, abs=TOLERANCE)


def test_entity_absent_from_stratum_has_zero_one_probabilities():
    p0, p1 = zero_one_probabilities(M=6, K=2, n=0)
    assert p0 == 1.0
    assert p1 == 0.0


def test_identical_input_returns_identical_analytical_result():
    assert build_stage_n0_result() == build_stage_n0_result()


def test_only_n0_not_full_stage_n_is_implemented(result):
    assert result["full_stage_n_implemented"] is False
