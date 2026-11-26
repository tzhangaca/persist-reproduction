import numpy as np
import pandas as pd

from ..config import ConfigurationError
from .base import ManifestAdapter, validate_required_core_fields

IBM_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M"
IBM_EVENT_TIMESTAMP = "__event_timestamp"
IBM_ENTITY_ID = "__entity_id"
IBM_SOURCE_ROW_ID = "__source_row_id"


class IBMAdapter(ManifestAdapter):
    """Manifest-gated IBM adapter scaffold."""

    environment = "ibm"
    source_type = "static_dataset"


def assign_ibm_source_row_id(raw_frame: pd.DataFrame) -> pd.DataFrame:
    """Assign zero-based physical data-row IDs before any row transformation."""
    if IBM_SOURCE_ROW_ID in raw_frame.columns:
        raise ConfigurationError(f"{IBM_SOURCE_ROW_ID} already exists")
    result = raw_frame.copy()
    result.insert(0, IBM_SOURCE_ROW_ID, np.arange(len(result), dtype=np.int64))
    return result


def _validated_integer_identifier(values: pd.Series, field: str) -> pd.Series:
    """Validate an IBM identifier without truncation or lossy coercion."""
    try:
        numeric = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"IBM {field} must contain integer identifiers") from error
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ConfigurationError(f"IBM {field} must contain finite nonmissing integer identifiers")
    if not np.equal(numeric.to_numpy(dtype=float), np.floor(numeric.to_numpy(dtype=float))).all():
        raise ConfigurationError(f"IBM {field} must contain integer identifiers")
    try:
        return numeric.astype("int64")
    except (TypeError, ValueError, OverflowError) as error:
        raise ConfigurationError(f"IBM {field} identifiers exceed the supported integer range") from error


def build_ibm_primary_entity(frame: pd.DataFrame) -> pd.Series:
    """Create the collision-free primary entity as the ordered integer tuple (User, Card)."""
    absent = [field for field in ("User", "Card") if field not in frame.columns]
    if absent:
        raise ConfigurationError(f"IBM primary entity source fields are absent: {absent}")
    users = _validated_integer_identifier(frame["User"], "User")
    cards = _validated_integer_identifier(frame["Card"], "Card")
    return pd.Series(list(zip(users.tolist(), cards.tolist())), index=frame.index, name=IBM_ENTITY_ID, dtype=object)


def build_ibm_user_only_sensitivity_entity(frame: pd.DataFrame) -> pd.Series:
    """Create the pre-outcome supplemental User-only entity definition."""
    if "User" not in frame.columns:
        raise ConfigurationError("IBM User sensitivity source field is absent")
    users = _validated_integer_identifier(frame["User"], "User")
    return users.astype("string").rename("User")


def parse_ibm_amount(values: pd.Series) -> pd.Series:
    """Strip the documented currency prefix and parse amounts strictly."""
    text = values.astype("string")
    if text.isna().any() or not text.str.startswith("$", na=False).all():
        raise ConfigurationError("IBM Amount must be nonmissing and begin with '$'")
    try:
        return pd.to_numeric(text.str.slice(1), errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("IBM Amount numeric parsing failed") from error


def parse_ibm_core(frame_with_source_ids: pd.DataFrame) -> pd.DataFrame:
    """Construct the frozen timestamp and amount without changing source-row IDs."""
    required_source = [IBM_SOURCE_ROW_ID, "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Is Fraud?"]
    absent = [field for field in required_source if field not in frame_with_source_ids.columns]
    if absent:
        raise ConfigurationError(f"Required IBM fields are absent: {absent}")
    result = frame_with_source_ids.copy()
    result[IBM_ENTITY_ID] = build_ibm_primary_entity(result)
    try:
        date_text = (
            pd.to_numeric(result["Year"], errors="raise").astype(int).astype(str).str.zfill(4) + "-"
            + pd.to_numeric(result["Month"], errors="raise").astype(int).astype(str).str.zfill(2) + "-"
            + pd.to_numeric(result["Day"], errors="raise").astype(int).astype(str).str.zfill(2) + " "
            + result["Time"].astype("string")
        )
        result[IBM_EVENT_TIMESTAMP] = pd.to_datetime(date_text, format=IBM_TIMESTAMP_FORMAT, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("IBM composite timestamp parsing failed") from error
    result["Amount"] = parse_ibm_amount(result["Amount"])
    result["User"] = _validated_integer_identifier(result["User"], "User").astype("string")
    result["Card"] = _validated_integer_identifier(result["Card"], "Card").astype("string")
    required_final = [IBM_ENTITY_ID, IBM_EVENT_TIMESTAMP, "Is Fraud?", "Amount", IBM_SOURCE_ROW_ID]
    validate_required_core_fields(result, required_fields=required_final, transaction_id_field=IBM_SOURCE_ROW_ID)
    return result


def ibm_mcc_as_categorical(values: pd.Series) -> pd.Series:
    """Represent integer-coded MCC values with categorical semantics."""
    if values.isna().any():
        raise ConfigurationError("Missing MCC handling requires the frozen non-core categorical path")
    return values.astype("string")
