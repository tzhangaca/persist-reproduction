"""Generic v0.1 API for auditing concentration of externally supplied FP flags."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Hashable, Sequence

import numpy as np
import pandas as pd

from .config import ConfigurationError


@dataclass(frozen=True)
class AuditPersistenceResult:
    """Structured persistence result over an externally supplied binary FP stream."""

    eligible_entity_count: int
    repeated_fp_entity_count: int
    observed_repeat_fp_proportion: float
    null_expected_repeat_fp_proportion: float
    excess_repeat_fp_percentage_points: float
    observed_expected_ratio: float
    excess_repeated_fp_entity_count: float
    null_interval_95: tuple[float, float]
    permutation_replicates: int
    random_seed: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_binary_flags(flags: Sequence[int | bool]) -> np.ndarray:
    values = np.asarray(flags)
    if values.ndim != 1 or values.size == 0:
        raise ConfigurationError("false_positive_flags must be a nonempty one-dimensional stream")
    if not np.isin(values, [0, 1, False, True]).all():
        raise ConfigurationError("false_positive_flags must be binary")
    return values.astype(np.int8)


def audit_persistence(
    entity_ids: Sequence[Hashable],
    false_positive_flags: Sequence[int | bool],
    *,
    strata: Sequence[Hashable] | None = None,
    exposure_min: int = 1,
    exposure_max: int | None = None,
    minimum_false_positives: int = 2,
    permutation_replicates: int = 2000,
    random_seed: int = 2026091601,
) -> AuditPersistenceResult:
    """Audit repeated FPs without assuming how an external system created the flags.

    Every input row represents an eligible legitimate event. The function does not
    choose a score threshold and deliberately does not hard-code the paper's 2%
    retrospective operating point.
    """
    flags = _validate_binary_flags(false_positive_flags)
    entities = np.asarray(entity_ids, dtype=object)
    if entities.ndim != 1 or len(entities) != len(flags):
        raise ConfigurationError("entity_ids and false_positive_flags must have equal one-dimensional length")
    if pd.isna(entities).any():
        raise ConfigurationError("entity_ids must be nonmissing")
    if not isinstance(exposure_min, int) or exposure_min < 1:
        raise ConfigurationError("exposure_min must be a positive integer")
    if exposure_max is not None and (not isinstance(exposure_max, int) or exposure_max < exposure_min):
        raise ConfigurationError("exposure_max must be null or an integer at least exposure_min")
    if not isinstance(minimum_false_positives, int) or minimum_false_positives < 1:
        raise ConfigurationError("minimum_false_positives must be a positive integer")
    if not isinstance(permutation_replicates, int) or permutation_replicates < 1:
        raise ConfigurationError("permutation_replicates must be a positive integer")
    if strata is None:
        stratum_values = np.zeros(len(flags), dtype=np.int8)
    else:
        stratum_values = np.asarray(strata, dtype=object)
        if stratum_values.ndim != 1 or len(stratum_values) != len(flags) or pd.isna(stratum_values).any():
            raise ConfigurationError("strata must be nonmissing and aligned with the flag stream")

    frame = pd.DataFrame({"entity": entities, "fp": flags, "stratum": stratum_values})
    exposure = frame.groupby("entity", sort=False).size()
    eligible_mask = exposure >= exposure_min
    if exposure_max is not None:
        eligible_mask &= exposure <= exposure_max
    eligible_entities = exposure.index[eligible_mask]
    if len(eligible_entities) == 0:
        raise ConfigurationError("No entity satisfies the requested exposure population")

    def statistic(candidate_flags: np.ndarray) -> tuple[float, int]:
        candidate = pd.DataFrame({"entity": entities, "fp": candidate_flags})
        counts = candidate.groupby("entity", sort=False)["fp"].sum().reindex(eligible_entities)
        repeated = int((counts >= minimum_false_positives).sum())
        return repeated / len(eligible_entities), repeated

    observed, observed_count = statistic(flags)
    positions = tuple(group.index.to_numpy(dtype=int) for _, group in frame.groupby("stratum", sort=False))
    rng = np.random.default_rng(random_seed)
    null_values = np.empty(permutation_replicates, dtype=float)
    for replicate in range(permutation_replicates):
        permuted = flags.copy()
        for indices in positions:
            permuted[indices] = rng.permutation(flags[indices])
        null_values[replicate] = statistic(permuted)[0]
    expectation = float(null_values.mean())
    interval = tuple(float(value) for value in np.quantile(null_values, [0.025, 0.975]))
    ratio = observed / expectation if expectation > 0 else (float("inf") if observed > 0 else float("nan"))
    return AuditPersistenceResult(
        eligible_entity_count=int(len(eligible_entities)),
        repeated_fp_entity_count=observed_count,
        observed_repeat_fp_proportion=float(observed),
        null_expected_repeat_fp_proportion=expectation,
        excess_repeat_fp_percentage_points=float((observed - expectation) * 100),
        observed_expected_ratio=float(ratio),
        excess_repeated_fp_entity_count=float(observed_count - expectation * len(eligible_entities)),
        null_interval_95=interval,
        permutation_replicates=permutation_replicates,
        random_seed=random_seed,
    )


def demo() -> AuditPersistenceResult:
    """Return a tiny deterministic example with visibly concentrated FP flags."""
    entities = ["A"] * 3 + ["B"] * 3 + ["C"] * 3 + ["D"] * 3
    flags = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    strata = ["day-1"] * 6 + ["day-2"] * 6
    return audit_persistence(
        entities,
        flags,
        strata=strata,
        exposure_min=3,
        exposure_max=3,
        permutation_replicates=100,
        random_seed=7,
    )
