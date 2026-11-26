"""Typed result objects used across the audit package."""

from dataclasses import dataclass
from typing import Hashable

import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    training: pd.Series
    validation: pd.Series
    audit: pd.Series


@dataclass(frozen=True)
class ExactSelection:
    transaction_ids: tuple[Hashable, ...]
    k: int


@dataclass(frozen=True)
class AmountBins:
    cutpoints: tuple[float, ...]

    @property
    def effective_bins(self) -> int:
        return len(self.cutpoints) + 1


@dataclass(frozen=True)
class PersistenceSummary:
    numerator: int
    denominator: int
    proportion: float


@dataclass(frozen=True)
class NullReference:
    replicates: tuple[float, ...]
    expectation: float
    interval_95: tuple[float, float]


@dataclass(frozen=True)
class BootstrapResult:
    differences: tuple[float, ...]
    estimate: float
    interval: tuple[float, float]
    draws: tuple[tuple[Hashable, ...], ...]


@dataclass(frozen=True)
class ManifestResult:
    constants_valid: bool
    readiness: dict[str, bool]
    errors: tuple[str, ...]
    unresolved: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return self.constants_valid and all(self.readiness.values()) and not self.errors and not self.unresolved

