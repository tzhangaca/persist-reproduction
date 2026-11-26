import pandas as pd

from fp_persistence.temporal import make_temporal_split


def test_final_31_validation_31_and_earlier_training():
    timestamps = pd.Series(pd.date_range("2026-01-01", periods=70, freq="D"))
    split = make_temporal_split(timestamps)
    assert (split.audit.sum(), split.validation.sum(), split.training.sum()) == (31, 31, 8)
    assert timestamps[split.training].max() < timestamps[split.validation].min()
    assert timestamps[split.validation].max() < timestamps[split.audit].min()


def test_available_days_drive_split():
    timestamps = pd.Series(pd.date_range("2026-01-01", periods=65, freq="2D"))
    split = make_temporal_split(timestamps)
    assert (split.audit.sum(), split.validation.sum(), split.training.sum()) == (31, 31, 3)

