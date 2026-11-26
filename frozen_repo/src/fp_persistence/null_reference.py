"""Training-defined amount bins and context-preserving null reference."""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from .config import ConfigurationError
from .schema import AmountBins, NullReference

WITH_COARSE_CONTEXT_HIERARCHY = (
    ("calendar_day", "six_hour_block", "amount_bin", "coarse_context"),
    ("calendar_day", "six_hour_block", "amount_bin"),
    ("calendar_day", "six_hour_block"),
    ("calendar_day",),
)
NO_COARSE_CONTEXT_HIERARCHY = (
    ("calendar_day", "six_hour_block", "amount_bin"),
    ("calendar_day", "six_hour_block"),
    ("calendar_day",),
)


def primary_context_hierarchy(environment: str) -> tuple[tuple[str, ...], ...]:
    """Return the frozen environment-specific primary null hierarchy."""
    if environment in {"sparkov", "ibm"}:
        return WITH_COARSE_CONTEXT_HIERARCHY
    if environment == "fraud_detection_handbook":
        return NO_COARSE_CONTEXT_HIERARCHY
    raise ConfigurationError(f"Unknown confirmation environment: {environment}")


def harmonized_no_coarse_context_hierarchy(environment: str) -> tuple[tuple[str, ...], ...]:
    """Return the supplemental common-schema hierarchy for Sparkov or IBM."""
    if environment not in {"sparkov", "ibm"}:
        raise ConfigurationError("The supplemental harmonized no-coarse null applies only to Sparkov and IBM")
    return NO_COARSE_CONTEXT_HIERARCHY


def fit_training_amount_bins(training_legitimate_amounts: pd.Series) -> AmountBins:
    """Fit unique interior empirical-quintile cutpoints from training legitimate amounts."""
    amounts = pd.to_numeric(training_legitimate_amounts, errors="raise")
    if amounts.empty or amounts.isna().any():
        raise ConfigurationError("Nonmissing training legitimate amounts are required")
    candidates = np.unique(amounts.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy(dtype=float))
    low, high = float(amounts.min()), float(amounts.max())
    interior = candidates[(candidates > low) & (candidates < high)]
    return AmountBins(tuple(float(value) for value in interior))


def apply_amount_bins(amounts: pd.Series, bins: AmountBins) -> pd.Series:
    """Apply frozen cutpoints with implicit negative/positive infinite bounds."""
    numeric = pd.to_numeric(amounts, errors="raise")
    if numeric.isna().any():
        raise ConfigurationError("Missing amounts require a frozen dataset-specific rule")
    values = np.searchsorted(np.asarray(bins.cutpoints), numeric.to_numpy(), side="right")
    return pd.Series(values, index=amounts.index, name="amount_bin", dtype="int64")


def build_context_strata(
    frame: pd.DataFrame, *, hierarchy: Sequence[Sequence[str]], minimum_stratum_size: int = 20,
) -> pd.DataFrame:
    """Construct a deterministic, disjoint residual hierarchy with audit fields."""
    if not hierarchy:
        raise ConfigurationError("A resolved context hierarchy is required")
    output = pd.DataFrame(index=frame.index, columns=["final_stratum_id", "fallback_level", "final_stratum_size"])
    unresolved = pd.Series(True, index=frame.index)
    for level, columns in enumerate(hierarchy, start=1):
        if not unresolved.any():
            break
        if missing := set(columns) - set(frame.columns):
            raise ConfigurationError(f"Missing context fields: {sorted(missing)}")
        subset = frame.loc[unresolved, list(columns)]
        keys = subset.astype(str).agg("|".join, axis=1)
        counts = keys.groupby(keys).transform("size")
        final_level = level == len(hierarchy)
        accepted = pd.Series(True, index=keys.index) if final_level else counts >= minimum_stratum_size
        indices = keys.index[accepted]
        output.loc[indices, "final_stratum_id"] = keys.loc[indices].map(
            lambda value: f"L{level}:{','.join(columns)}::{value}"
        )
        output.loc[indices, "fallback_level"] = level
        output.loc[indices, "final_stratum_size"] = counts.loc[indices]
        unresolved.loc[indices] = False
    if unresolved.any():
        raise ConfigurationError("Final calendar-day fallback failed to cover all rows")
    output["fallback_level"] = output["fallback_level"].astype(int)
    output["final_stratum_size"] = output["final_stratum_size"].astype(int)
    return output


def simulate_context_reference(
    frame: pd.DataFrame, *, stratum_column: str, false_positive_column: str,
    statistic: Callable[[pd.DataFrame], float], replicates: int, rng_seed: int,
) -> NullReference:
    """Randomly reassign realized FP flags independently inside final strata."""
    working = frame.reset_index(drop=True)
    if working[stratum_column].isna().any():
        raise ConfigurationError("Every row must have a final resolved stratum")
    positions = [index.to_numpy() for index in working.groupby(stratum_column).groups.values()]
    original = working[false_positive_column].to_numpy(copy=True)
    rng = np.random.default_rng(rng_seed)
    statistics: list[float] = []
    for _ in range(replicates):
        reassigned = original.copy()
        for group in positions:
            reassigned[group] = rng.permutation(original[group])
        candidate = working.copy()
        candidate[false_positive_column] = reassigned
        statistics.append(float(statistic(candidate)))
    values = np.asarray(statistics)
    interval = tuple(float(x) for x in np.quantile(values, [0.025, 0.975]))
    return NullReference(tuple(statistics), float(values.mean()), interval)
