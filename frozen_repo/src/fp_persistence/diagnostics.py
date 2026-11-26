"""Rank-invariant alert-set diagnostics."""

from collections.abc import Collection
from typing import Hashable


def compute_alert_set_overlap(left: Collection[Hashable], right: Collection[Hashable]) -> float:
    """Return Jaccard overlap between two alert sets."""
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a | b else 1.0


def compute_alert_churn(left: Collection[Hashable], right: Collection[Hashable]) -> float:
    """Return one minus intersection over K for equal-size sets."""
    a, b = set(left), set(right)
    if len(a) != len(b):
        raise ValueError("Churn requires equal-size alert sets")
    return 1.0 - len(a & b) / len(a) if a else 0.0

