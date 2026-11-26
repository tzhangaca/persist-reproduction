import pytest

from fp_persistence.diagnostics import compute_alert_churn, compute_alert_set_overlap


def test_overlap_and_exact_churn_formula():
    assert compute_alert_set_overlap({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert compute_alert_churn({1, 2}, {2, 3}) == 0.5
    with pytest.raises(ValueError):
        compute_alert_churn({1}, {1, 2})

