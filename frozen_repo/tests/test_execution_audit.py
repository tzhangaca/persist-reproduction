import pandas as pd
import pytest

from fp_persistence.config import ConfigurationError
from fp_persistence.execution_audit import verify_temporal_coverage


def test_temporal_coverage_requires_consecutive_validation_and_audit_windows():
    days = pd.date_range("2026-01-01", periods=70, freq="D")
    coverage = verify_temporal_coverage(days)
    assert coverage.training_end == "2026-01-08"
    assert coverage.validation_start == "2026-01-09"
    assert coverage.validation_end == "2026-02-08"
    assert coverage.audit_start == "2026-02-09"
    assert coverage.audit_end == "2026-03-11"
    with pytest.raises(ConfigurationError):
        verify_temporal_coverage(days.delete(-10))
