"""Frozen predictive-feature policies and deterministic feature derivations."""

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

import pandas as pd

from .config import ConfigurationError

MISSING_STATE = "__MISSING__"

ELIGIBLE_FEATURES: dict[str, dict[str, tuple[str, ...]]] = {
    "sparkov": {
        "numeric": ("amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age_years"),
        "categorical": (
            "category", "gender", "city", "state", "zip", "job",
            "event_hour", "event_day_of_week", "event_month",
        ),
    },
    "ibm": {
        "numeric": ("Amount",),
        "categorical": (
            "Use Chip", "Merchant City", "Merchant State", "Zip", "MCC",
            "event_hour", "event_day_of_week", "event_month",
        ),
    },
    "fraud_detection_handbook": {
        "numeric": ("TX_AMOUNT",),
        "categorical": ("event_hour", "event_day_of_week", "event_month"),
    },
}

FEATURE_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "sparkov": (
        "", "cc_num", "trans_num", "is_fraud", "trans_date_trans_time", "unix_time",
        "first", "last", "street", "merchant", "dob",
    ),
    "ibm": (
        "User", "Card", "__entity_id", "__source_row_id", "Is Fraud?", "Year", "Month", "Day", "Time",
        "__event_timestamp", "Merchant Name", "Errors?",
    ),
    "fraud_detection_handbook": (
        "CUSTOMER_ID", "TRANSACTION_ID", "TX_FRAUD", "TX_FRAUD_SCENARIO",
        "TERMINAL_ID", "TX_DATETIME", "TX_TIME_SECONDS", "TX_TIME_DAYS",
    ),
}


def all_eligible_features(environment: str) -> tuple[str, ...]:
    """Return the exact frozen feature list in numeric-then-categorical order."""
    try:
        policy = ELIGIBLE_FEATURES[environment]
    except KeyError as error:
        raise ConfigurationError(f"Unknown confirmation environment: {environment}") from error
    return policy["numeric"] + policy["categorical"]


def derive_common_temporal_features(canonical_timestamps: pd.Series) -> pd.DataFrame:
    """Derive the three frozen categorical time features from canonical timestamps."""
    try:
        timestamps = pd.to_datetime(canonical_timestamps, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("Canonical event timestamp parsing failed") from error
    if timestamps.isna().any():
        raise ConfigurationError("Canonical event timestamps must be nonmissing")
    return pd.DataFrame(
        {
            "event_hour": timestamps.dt.hour.astype("int64"),
            "event_day_of_week": timestamps.dt.dayofweek.astype("int64"),
            "event_month": timestamps.dt.month.astype("int64"),
        },
        index=canonical_timestamps.index,
    )


def derive_sparkov_age_years(dob: pd.Series, event_timestamps: pd.Series) -> pd.Series:
    """Calculate completed calendar years at each Sparkov transaction date."""
    if not dob.index.equals(event_timestamps.index):
        raise ConfigurationError("DOB and event timestamp indices must align")
    try:
        births = pd.to_datetime(dob, format="%Y-%m-%d", errors="raise")
        events = pd.to_datetime(event_timestamps, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("Sparkov DOB or event timestamp parsing failed") from error
    if births.isna().any() or events.isna().any():
        raise ConfigurationError("Sparkov DOB and event timestamps must be nonmissing")
    birthday_not_reached = (events.dt.month < births.dt.month) | (
        (events.dt.month == births.dt.month) & (events.dt.day < births.dt.day)
    )
    ages = events.dt.year - births.dt.year - birthday_not_reached.astype(int)
    if (ages < 0).any():
        raise ConfigurationError("Sparkov DOB cannot occur after the transaction date")
    return ages.astype("int64").rename("age_years")


def canonicalize_us_zip(values: pd.Series) -> pd.Series:
    """Canonicalize integer-like US ZIP values as five-character categorical strings."""
    canonical: list[object] = []
    for value in values:
        if pd.isna(value):
            canonical.append(pd.NA)
            continue
        if isinstance(value, bool):
            raise ConfigurationError("ZIP values must be integer-like, not boolean")
        try:
            numeric = Decimal(str(value).strip())
        except (InvalidOperation, ValueError) as error:
            raise ConfigurationError(f"Malformed ZIP value: {value!r}") from error
        if not numeric.is_finite() or numeric != numeric.to_integral_value():
            raise ConfigurationError(f"Malformed non-integer-like ZIP value: {value!r}")
        integer = int(numeric)
        if integer < 0 or integer > 99999:
            raise ConfigurationError(f"ZIP value is outside the five-digit range: {value!r}")
        canonical.append(f"{integer:05d}")
    return pd.Series(canonical, index=values.index, name=values.name, dtype="string")


def validate_model_features(environment: str, feature_names: Sequence[str]) -> None:
    """Reject forbidden, duplicate, or non-frozen model inputs."""
    requested = tuple(feature_names)
    if len(requested) != len(set(requested)):
        raise ConfigurationError("Duplicate model features are prohibited")
    exclusions = set(FEATURE_EXCLUSIONS.get(environment, ()))
    forbidden = exclusions.intersection(requested)
    if forbidden:
        raise ConfigurationError(f"Forbidden fields in {environment} model input: {sorted(forbidden)}")
    allowed = set(all_eligible_features(environment))
    unknown = set(requested) - allowed
    if unknown:
        raise ConfigurationError(f"Non-frozen fields in {environment} model input: {sorted(unknown)}")


def build_model_feature_view(
    frame: pd.DataFrame, *, environment: str, active_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return only validated frozen inputs, failing loudly on policy violations."""
    features = tuple(active_features) if active_features is not None else all_eligible_features(environment)
    validate_model_features(environment, features)
    absent = [feature for feature in features if feature not in frame.columns]
    if absent:
        raise ConfigurationError(f"Required model features are absent: {absent}")
    return frame.loc[:, list(features)].copy()


def detect_training_zero_information(
    training: pd.DataFrame, feature_names: Sequence[str],
) -> tuple[str, ...]:
    """Identify no-observation or one-state features from training data only."""
    absent = [feature for feature in feature_names if feature not in training.columns]
    if absent:
        raise ConfigurationError(f"Eligible training features are absent: {absent}")
    omitted: list[str] = []
    for feature in feature_names:
        values = training[feature]
        if values.notna().sum() == 0:
            omitted.append(feature)
            continue
        effective = values.astype("object").where(values.notna(), MISSING_STATE)
        if effective.nunique(dropna=False) == 1:
            omitted.append(feature)
    return tuple(omitted)


def active_training_features(training: pd.DataFrame, feature_names: Sequence[str]) -> tuple[str, ...]:
    """Apply the frozen training-only zero-information omission rule."""
    omitted = set(detect_training_zero_information(training, feature_names))
    return tuple(feature for feature in feature_names if feature not in omitted)
