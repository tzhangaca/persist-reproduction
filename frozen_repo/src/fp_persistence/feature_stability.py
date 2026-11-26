"""Frozen training-only RQ3 feature-stability analysis."""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd

from .config import ConfigurationError
from .equivalence import MODEL_SEEDS
from .features import MISSING_STATE, active_training_features

UNKNOWN_STATE = "__UNKNOWN__"
RQ3_DECILE_PROBABILITIES = tuple(value / 10 for value in range(1, 10))


@dataclass(frozen=True)
class NumericRQ3Bins:
    cutpoints: tuple[float, ...]
    zero_information: bool


@dataclass(frozen=True)
class FeatureStabilityResult:
    feature: str
    feature_type: str
    stability_score: float | None
    mean_within_entropy: float
    global_entropy: float
    status: str
    numeric_cutpoints: tuple[float, ...] = ()


@dataclass(frozen=True)
class RQ3FeatureGroups:
    transaction_varying: tuple[str, ...]
    relatively_entity_stable: tuple[str, ...]
    middle_unassigned: str | None
    estimable: bool


@dataclass(frozen=True)
class RQ3ModelSpec:
    name: str
    configuration: str
    seed: int
    features: tuple[str, ...]


def eligible_training_entities(
    training: pd.DataFrame, *, entity_column: str, minimum_transactions: int = 5,
) -> tuple[Hashable, ...]:
    """Return primary entities meeting the frozen training-transaction minimum."""
    if entity_column not in training.columns:
        raise ConfigurationError(f"RQ3 entity field is absent: {entity_column}")
    if training[entity_column].isna().any():
        raise ConfigurationError("RQ3 entity identifiers must be nonmissing")
    counts = training.groupby(entity_column, sort=False).size()
    return tuple(counts[counts >= minimum_transactions].index.tolist())


def canonical_categorical_states(values: pd.Series) -> pd.Series:
    """Use training canonical values with an explicit missing state and no unknown state."""
    observed = values.dropna().astype(str)
    if UNKNOWN_STATE in set(observed):
        raise ConfigurationError("__UNKNOWN__ is prohibited inside training stability data")
    states = values.map(lambda value: MISSING_STATE if pd.isna(value) else str(value))
    return states.astype("string").rename(values.name)


def fit_numeric_rq3_deciles(training_values: pd.Series) -> NumericRQ3Bins:
    """Fit deterministic training-only decile cutpoints for RQ3 state construction."""
    try:
        numeric = pd.to_numeric(training_values, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("RQ3 numeric feature parsing failed") from error
    observed = numeric.dropna().astype(float)
    if observed.empty or observed.nunique() <= 1:
        return NumericRQ3Bins((), True)
    candidates = np.unique(observed.quantile(RQ3_DECILE_PROBABILITIES).to_numpy(dtype=float))
    low, high = float(observed.min()), float(observed.max())
    interior = candidates[(candidates > low) & (candidates < high)]
    return NumericRQ3Bins(tuple(float(value) for value in interior), False)


def apply_numeric_rq3_bins(values: pd.Series, bins: NumericRQ3Bins) -> pd.Series:
    """Map numeric values to frozen RQ3 bins with a separate missing state."""
    if bins.zero_information:
        raise ConfigurationError("A zero-information numeric feature cannot be ranked for RQ3")
    try:
        numeric = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("RQ3 numeric feature parsing failed") from error
    output = pd.Series(MISSING_STATE, index=values.index, name=values.name, dtype="string")
    observed = numeric.notna()
    bin_numbers = np.searchsorted(np.asarray(bins.cutpoints), numeric.loc[observed].to_numpy(dtype=float), side="right")
    output.loc[observed] = pd.Series(
        [f"bin_{number}" for number in bin_numbers], index=numeric.index[observed], dtype="string",
    )
    return output


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities[probabilities > 0]
    return float(-(positive * np.log(positive)).sum())


def entity_balanced_normalized_entropy_stability(
    states: pd.Series, entities: pd.Series, *, feature_name: str,
) -> FeatureStabilityResult:
    """Compute 1 - mean within-entity entropy / entity-balanced global entropy."""
    if not states.index.equals(entities.index):
        raise ConfigurationError("RQ3 states and entities must have aligned indices")
    if states.empty or entities.isna().any() or states.isna().any():
        raise ConfigurationError("RQ3 stability requires nonempty canonical states and entities")
    state_names = tuple(sorted(str(value) for value in states.unique()))
    entity_vectors: list[np.ndarray] = []
    entity_entropies: list[float] = []
    working = pd.DataFrame({"entity": entities, "state": states.astype(str)}, index=states.index)
    for _, group in working.groupby("entity", sort=False):
        frequencies = group["state"].value_counts(normalize=True)
        vector = np.asarray([float(frequencies.get(state, 0.0)) for state in state_names])
        entity_vectors.append(vector)
        entity_entropies.append(_entropy(vector))
    global_vector = np.mean(np.vstack(entity_vectors), axis=0)
    global_entropy = _entropy(global_vector)
    mean_within = float(np.mean(entity_entropies))
    if global_entropy == 0.0:
        return FeatureStabilityResult(
            feature_name, "canonical", None, mean_within, global_entropy, "training_zero_information",
        )
    score = 1.0 - mean_within / global_entropy
    tolerance = 1e-12
    if -tolerance <= score < 0:
        score = 0.0
    elif 1 < score <= 1 + tolerance:
        score = 1.0
    elif score < 0 or score > 1:
        raise ConfigurationError("RQ3 stability score exceeded mathematical bounds")
    return FeatureStabilityResult(feature_name, "canonical", float(score), mean_within, global_entropy, "valid")


def compute_training_feature_stability(
    training: pd.DataFrame,
    *,
    entity_column: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    minimum_transactions: int = 5,
) -> tuple[FeatureStabilityResult, ...]:
    """Compute the complete frozen RQ3 stability table from training data only."""
    features = tuple(numeric_features) + tuple(categorical_features)
    active = set(active_training_features(training, features))
    eligible_entities = eligible_training_entities(
        training, entity_column=entity_column, minimum_transactions=minimum_transactions,
    )
    eligible = training[training[entity_column].isin(eligible_entities)]
    results: list[FeatureStabilityResult] = []
    for feature in features:
        if feature not in active:
            results.append(FeatureStabilityResult(feature, "unranked", None, 0.0, 0.0, "training_zero_information"))
            continue
        if eligible.empty:
            results.append(FeatureStabilityResult(feature, "unranked", None, 0.0, 0.0, "not_estimable"))
            continue
        if feature in numeric_features:
            bins = fit_numeric_rq3_deciles(eligible[feature])
            if bins.zero_information:
                results.append(FeatureStabilityResult(feature, "numeric", None, 0.0, 0.0, "training_zero_information"))
                continue
            states = apply_numeric_rq3_bins(eligible[feature], bins)
            result = entity_balanced_normalized_entropy_stability(
                states, eligible[entity_column], feature_name=feature,
            )
            results.append(FeatureStabilityResult(
                result.feature, "numeric", result.stability_score, result.mean_within_entropy,
                result.global_entropy, result.status, bins.cutpoints,
            ))
        else:
            states = canonical_categorical_states(eligible[feature])
            result = entity_balanced_normalized_entropy_stability(
                states, eligible[entity_column], feature_name=feature,
            )
            results.append(FeatureStabilityResult(
                result.feature, "categorical", result.stability_score, result.mean_within_entropy,
                result.global_entropy, result.status,
            ))
    return tuple(results)


def canonical_feature_sha256(feature_name: str) -> str:
    """Return the deterministic tie-break key for a canonical feature name."""
    return hashlib.sha256(feature_name.encode("utf-8")).hexdigest()


def assign_rq3_feature_groups(scores: Mapping[str, float]) -> RQ3FeatureGroups:
    """Split valid scores into relative low/high halves with a possible median."""
    if any(not np.isfinite(score) or score < 0 or score > 1 for score in scores.values()):
        raise ConfigurationError("RQ3 grouping requires finite stability scores in [0, 1]")
    ranked = sorted(scores, key=lambda feature: (scores[feature], canonical_feature_sha256(feature)))
    count = len(ranked)
    if count < 2:
        return RQ3FeatureGroups((), (), ranked[0] if ranked else None, False)
    group_size = count // 2
    varying = tuple(ranked[:group_size])
    stable = tuple(ranked[-group_size:])
    middle = ranked[group_size] if count % 2 else None
    return RQ3FeatureGroups(varying, stable, middle, True)


def rq3_group_feature_views(frame: pd.DataFrame, groups: RQ3FeatureGroups) -> dict[str, pd.DataFrame]:
    """Build the two frozen group-only feature views."""
    if not groups.estimable:
        raise ConfigurationError("RQ3 group comparison is not estimable")
    required = set(groups.transaction_varying) | set(groups.relatively_entity_stable)
    absent = required - set(frame.columns)
    if absent:
        raise ConfigurationError(f"RQ3 group features are absent: {sorted(absent)}")
    return {
        "Stable-Group": frame.loc[:, list(groups.relatively_entity_stable)].copy(),
        "Varying-Group": frame.loc[:, list(groups.transaction_varying)].copy(),
    }


def build_rq3_model_specs(groups: RQ3FeatureGroups) -> tuple[RQ3ModelSpec, ...]:
    """Create the eight untuned LGBM-Base group-model runs."""
    if not groups.estimable:
        return ()
    return tuple(
        RQ3ModelSpec(name, "LGBM-Base", seed, features)
        for name, features in (
            ("Stable-Group", groups.relatively_entity_stable),
            ("Varying-Group", groups.transaction_varying),
        )
        for seed in MODEL_SEEDS
    )
