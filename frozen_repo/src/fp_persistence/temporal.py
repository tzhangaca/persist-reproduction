"""Past-to-future temporal partitioning."""

import pandas as pd

from .config import ConfigurationError
from .schema import TemporalSplit


def make_temporal_split(timestamps: pd.Series, *, audit_days: int = 31, validation_days: int = 31) -> TemporalSplit:
    """Assign final available days to audit and immediately preceding days to validation."""
    parsed = pd.to_datetime(timestamps, errors="raise")
    if parsed.isna().any():
        raise ConfigurationError("Missing timestamps are not permitted")
    calendar = parsed.dt.normalize()
    available = tuple(sorted(calendar.unique()))
    if len(available) < audit_days:
        raise ConfigurationError("Insufficient available days for the audit horizon")
    audit_set = set(available[-audit_days:])
    validation_set = set(available[:-audit_days][-validation_days:])
    audit = calendar.isin(audit_set)
    validation = calendar.isin(validation_set)
    training = ~(audit | validation)
    return TemporalSplit(training=training, validation=validation, audit=audit)

