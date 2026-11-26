import pytest

from fp_persistence import audit_persistence, demo


def test_audit_persistence_known_observed_and_deterministic_null():
    entities = ["A", "A", "B", "B"]
    flags = [1, 1, 0, 0]
    strata = ["s1", "s2", "s1", "s2"]
    first = audit_persistence(
        entities,
        flags,
        strata=strata,
        exposure_min=2,
        exposure_max=2,
        permutation_replicates=10_000,
        random_seed=11,
    )
    second = audit_persistence(
        entities,
        flags,
        strata=strata,
        exposure_min=2,
        exposure_max=2,
        permutation_replicates=10_000,
        random_seed=11,
    )
    assert first == second
    assert first.observed_repeat_fp_proportion == 0.5
    assert first.repeated_fp_entity_count == 1
    assert first.null_expected_repeat_fp_proportion == pytest.approx(0.25, abs=0.02)
    assert first.null_interval_95 == (0.0, 0.5)


def test_generic_api_does_not_embed_paper_operating_point_and_demo_is_structured():
    result = audit_persistence(
        ["a", "a", "b", "b"],
        [1, 1, 0, 0],
        exposure_min=2,
        permutation_replicates=5,
        random_seed=3,
    )
    assert not hasattr(result, "operating_point")
    assert demo().permutation_replicates == 100
    assert set(result.to_dict()) >= {
        "observed_repeat_fp_proportion",
        "null_expected_repeat_fp_proportion",
        "excess_repeat_fp_percentage_points",
    }
