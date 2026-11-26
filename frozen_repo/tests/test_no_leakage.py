import pandas as pd
import pytest

from fp_persistence.config import ConfigurationError
from fp_persistence.temporal import make_temporal_split
from fp_persistence.validation import validate_no_identifier_features


def test_training_subset_and_identifier_rejection():
    frame = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=70), "entity": ["e"] * 70, "feature": range(70)})
    split = make_temporal_split(frame["time"])
    assert frame.loc[split.training, "feature"].tolist() == list(range(8))
    with pytest.raises(ConfigurationError):
        validate_no_identifier_features(["amount", "entity_id"], ["entity_id", "transaction_id"])
