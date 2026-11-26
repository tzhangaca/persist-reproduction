"""Training-fitted preprocessing with frozen validation/audit application."""

from dataclasses import dataclass
from typing import Mapping, Sequence

import pandas as pd

from .config import ConfigurationError
from .features import MISSING_STATE, active_training_features

UNKNOWN_STATE = "__UNKNOWN__"


@dataclass(frozen=True)
class TrainingPreprocessor:
    """Immutable preprocessing state learned from the training partition only."""

    active_features: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    categorical_vocabulary: Mapping[str, tuple[str, ...]]


def fit_training_preprocessor(
    training: pd.DataFrame,
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> TrainingPreprocessor:
    """Fit zero-information filtering and category vocabularies on training only."""
    numeric = tuple(numeric_features)
    categorical = tuple(categorical_features)
    requested = numeric + categorical
    if len(requested) != len(set(requested)):
        raise ConfigurationError("Preprocessing feature lists must be disjoint and duplicate-free")
    absent = [feature for feature in requested if feature not in training.columns]
    if absent:
        raise ConfigurationError(f"Training preprocessing fields are absent: {absent}")
    active = active_training_features(training, requested)
    active_set = set(active)
    vocabulary = {
        feature: tuple(sorted(set(training[feature].dropna().astype("string").tolist())))
        for feature in categorical
        if feature in active_set
    }
    return TrainingPreprocessor(
        active_features=active,
        numeric_features=tuple(feature for feature in numeric if feature in active_set),
        categorical_features=tuple(feature for feature in categorical if feature in active_set),
        categorical_vocabulary=vocabulary,
    )


def apply_training_preprocessor(frame: pd.DataFrame, state: TrainingPreprocessor) -> pd.DataFrame:
    """Apply immutable training-fitted state without learning from later partitions."""
    absent = [feature for feature in state.active_features if feature not in frame.columns]
    if absent:
        raise ConfigurationError(f"Preprocessing fields are absent: {absent}")
    output = pd.DataFrame(index=frame.index)
    for feature in state.numeric_features:
        try:
            output[feature] = pd.to_numeric(frame[feature], errors="raise")
        except (TypeError, ValueError) as error:
            raise ConfigurationError(f"Numeric preprocessing failed for {feature}") from error
    for feature in state.categorical_features:
        vocabulary = set(state.categorical_vocabulary[feature])
        values = frame[feature].astype("string")
        canonical = values.where(values.isin(vocabulary), UNKNOWN_STATE)
        output[feature] = canonical.where(values.notna(), MISSING_STATE).astype("string")
    return output.loc[:, list(state.active_features)]
