"""Manifest-first dataset adapter base class."""

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

import pandas as pd

from ..config import ConfigurationError

MISSING_TOKEN = "__MISSING__"
UNKNOWN_TOKEN = "__UNKNOWN__"


@dataclass(frozen=True)
class DatasetFields:
    entity_id: str
    timestamp: str
    label: str
    amount: str
    transaction_id: str
    coarse_context: str | None


class ManifestAdapter:
    environment: str
    source_type: str

    def __init__(self, manifest: dict[str, Any]) -> None:
        self.settings = manifest.get("datasets", {}).get(self.environment, {})

    def resolve_fields(self) -> DatasetFields:
        """Resolve manifest mappings before any source is opened."""
        if self.settings.get("source_type") != self.source_type:
            raise ConfigurationError(f"{self.environment} source type is invalid")
        names = {key: self.settings.get(key) for key in ("entity_id_field", "timestamp_field", "label_field", "amount_field", "transaction_id_field")}
        missing = [key for key, value in names.items() if value in (None, "UNSET")]
        context = self.settings.get("coarse_context", {})
        if context.get("status") == "UNSET":
            missing.append("coarse_context.status")
        if missing:
            raise ConfigurationError(f"Unresolved mappings: {', '.join(missing)}")
        coarse = context.get("field") if context.get("status") == "AVAILABLE" else None
        return DatasetFields(names["entity_id_field"], names["timestamp_field"], names["label_field"], names["amount_field"], names["transaction_id_field"], coarse)


def validate_required_core_fields(
    frame: pd.DataFrame, *, required_fields: Sequence[str], transaction_id_field: str,
) -> None:
    """Fail on absent, missing, blank, or nonunique required core values."""
    absent = [field for field in required_fields if field not in frame.columns]
    if absent:
        raise ConfigurationError(f"Required core fields are absent: {absent}")
    invalid: list[str] = []
    for field in required_fields:
        values = frame[field]
        blank = values.astype("string").str.strip().eq("").fillna(False)
        if values.isna().any() or blank.any():
            invalid.append(field)
    if invalid:
        raise ConfigurationError(f"Required core fields contain missing/blank values: {invalid}")
    if frame[transaction_id_field].duplicated().any():
        raise ConfigurationError("Deterministic transaction/event IDs must be unique")


def fit_training_categorical_vocabulary(training_values: pd.Series) -> tuple[str, ...]:
    """Fit a deterministic categorical vocabulary from training values only."""
    observed = {str(value) for value in training_values.dropna()}
    reserved = observed.intersection({MISSING_TOKEN, UNKNOWN_TOKEN})
    if reserved:
        raise ConfigurationError(f"Raw categories collide with reserved tokens: {sorted(reserved)}")
    return tuple(sorted(observed))


def apply_categorical_vocabulary(values: pd.Series, vocabulary: Sequence[str]) -> pd.Series:
    """Map missing and unseen categories without expanding the training vocabulary."""
    known = set(vocabulary)
    encoded = values.map(lambda value: MISSING_TOKEN if pd.isna(value) else (str(value) if str(value) in known else UNKNOWN_TOKEN))
    return encoded.astype("string")
