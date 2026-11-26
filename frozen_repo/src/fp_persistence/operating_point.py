"""Deterministic exact-budget alert selection."""

from typing import Any, Hashable

import pandas as pd

from .config import ConfigurationError
from .schema import ExactSelection


def exact_budget_k(n_legitimate: int, config: dict[str, Any]) -> int:
    """Calculate the frozen 2% nearest-integer-half-up budget with integer arithmetic."""
    if isinstance(n_legitimate, bool) or not isinstance(n_legitimate, int) or n_legitimate < 0:
        raise ConfigurationError("Legitimate count must be a nonnegative integer")
    if config.get("fraction") != 0.02 or config.get("exact_budget_k_rounding") != "nearest_integer_half_up":
        raise ConfigurationError("Frozen exact-budget configuration is invalid")
    return (n_legitimate + 25) // 50


def select_exact_legitimate_fraction(
    frame: pd.DataFrame, *, score_column: str, legitimate_column: str,
    transaction_id_column: str, operating_point_config: dict[str, Any],
) -> ExactSelection:
    """Rank legitimate rows by descending score and deterministic ascending ID."""
    eligible = frame.loc[frame[legitimate_column].astype(bool)].copy()
    ids = eligible[transaction_id_column]
    if ids.isna().any() or ids.duplicated().any():
        raise ConfigurationError("Transaction IDs must be nonmissing and unique")
    k = exact_budget_k(len(eligible), operating_point_config)
    ranked = eligible.sort_values([score_column, transaction_id_column], ascending=[False, True], kind="mergesort")
    selected: tuple[Hashable, ...] = tuple(ranked.iloc[:k][transaction_id_column])
    return ExactSelection(selected, k)

