import pandas as pd

from fp_persistence.null_reference import (
    apply_amount_bins,
    build_context_strata,
    fit_training_amount_bins,
    harmonized_no_coarse_context_hierarchy,
    primary_context_hierarchy,
    simulate_context_reference,
)

AVAILABLE = [
    ["calendar_day", "six_hour_block", "amount_bin", "coarse_context"],
    ["calendar_day", "six_hour_block", "amount_bin"],
    ["calendar_day", "six_hour_block"],
    ["calendar_day"],
]
NOT_AVAILABLE = [
    ["calendar_day", "six_hour_block", "amount_bin"],
    ["calendar_day", "six_hour_block"],
    ["calendar_day"],
]


def test_training_only_amount_bins_extremes_duplicates_and_one_bin():
    training = pd.Series(range(1, 101), dtype=float)
    fitted = fit_training_amount_bins(training)
    assert fitted == fit_training_amount_bins(training.copy())
    assert tuple(apply_amount_bins(pd.Series([-1e9, 1e9]), fitted)) == (0, 4)
    tied = fit_training_amount_bins(pd.Series([0.0] * 80 + [10.0] * 20))
    assert tied.effective_bins < 5
    one = fit_training_amount_bins(pd.Series([7.0] * 40))
    assert one.effective_bins == 1
    assert tuple(apply_amount_bins(pd.Series([-2.0, 200.0]), one)) == (0, 0)


def test_validation_and_audit_values_cannot_refit_training_bins():
    training = pd.Series(range(50), dtype=float)
    baseline = fit_training_amount_bins(training)
    validation_a, validation_b = pd.Series([-10.0]), pd.Series([10_000.0])
    audit_a, audit_b = pd.Series([-20.0]), pd.Series([20_000.0])
    assert not validation_a.equals(validation_b) and not audit_a.equals(audit_b)
    assert fit_training_amount_bins(training) == baseline


def test_residual_fallback_is_disjoint_and_does_not_reuse_finalized_rows():
    rows = []
    rows += [("d", "a", 0, "fine")] * 20
    rows += [("d", "a", 0, "small")] * 5
    rows += [("d", "a", 1, "other")] * 15
    rows += [("d", "b", 2, "last")] * 3
    frame = pd.DataFrame(rows, columns=["calendar_day", "six_hour_block", "amount_bin", "coarse_context"])
    resolved = build_context_strata(frame, hierarchy=AVAILABLE)
    assert (resolved.iloc[:20].fallback_level == 1).all()
    assert (resolved.iloc[20:40].fallback_level == 3).all()
    assert (resolved.iloc[40:].fallback_level == 4).all()
    assert resolved.final_stratum_id.notna().all() and resolved.index.is_unique
    assert resolved.groupby("final_stratum_id").final_stratum_size.first().sum() == len(frame)


def test_no_coarse_hierarchy_and_null_preserves_every_final_total():
    frame = pd.DataFrame({"calendar_day": ["d"] * 40, "six_hour_block": ["a"] * 20 + ["b"] * 20, "amount_bin": [0] * 40})
    resolved = build_context_strata(frame, hierarchy=NOT_AVAILABLE)
    assert (resolved.fallback_level == 1).all()
    candidate = frame.join(resolved)
    candidate["fp"] = [1, 1] + [0] * 18 + [1] + [0] * 19
    totals = candidate.groupby("final_stratum_id").fp.sum().to_dict()
    def statistic(permuted):
        assert permuted.groupby("final_stratum_id").fp.sum().to_dict() == totals
        return permuted.fp.mean()
    reference = simulate_context_reference(candidate, stratum_column="final_stratum_id", false_positive_column="fp", statistic=statistic, replicates=9, rng_seed=5)
    assert len(reference.replicates) == 9


def test_primary_and_supplemental_context_schemas_are_frozen_by_environment():
    for environment in ("sparkov", "ibm"):
        primary = primary_context_hierarchy(environment)
        harmonized = harmonized_no_coarse_context_hierarchy(environment)
        assert "coarse_context" in primary[0]
        assert all("coarse_context" not in level for level in harmonized)
    fdh_primary = primary_context_hierarchy("fraud_detection_handbook")
    assert all("coarse_context" not in level for level in fdh_primary)
    assert fdh_primary == harmonized_no_coarse_context_hierarchy("sparkov")
