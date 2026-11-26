"""Independent synthetic implementation of the frozen Phase 1B sensitivity.

This module contains no FDH paths or model code.  It implements only the
post-confirmatory fixed-decision entity-cluster bootstrap defined by the
Phase 1B protocol and exact conditional-reference mathematics needed to test
that design on artificial fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
import math
from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = (
    "event_id",
    "entity_id",
    "legitimate",
    "final_stratum",
    "left_flag",
    "right_flag",
)


class Phase1BValidationError(ValueError):
    """A synthetic input or a completed replicate violates the frozen design."""


@dataclass(frozen=True)
class ModelStatistic:
    status: str
    eligible_entity_count: int
    repeated_entity_count: int
    observed_proportion: float | None
    reference_expectation: float | None
    excess_percentage_points: float | None
    stratum_counts: tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class PairedStatistic:
    left: ModelStatistic
    right: ModelStatistic
    paired_excess_difference_percentage_points: float | None


def _validate_binary(series: pd.Series, name: str) -> pd.Series:
    values: list[int] = []
    for value in series.tolist():
        if type(value) is bool or isinstance(value, np.bool_):
            values.append(int(value))
        elif type(value) is int or isinstance(value, np.integer):
            integer = int(value)
            if integer not in {0, 1}:
                raise Phase1BValidationError(f"{name} must be binary")
            values.append(integer)
        else:
            raise Phase1BValidationError(f"{name} must be binary")
    return pd.Series(values, index=series.index, dtype="int8")


def validate_fixture(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise Phase1BValidationError("fixture must be a nonempty dataframe")
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise Phase1BValidationError(f"missing fixture columns: {sorted(missing)}")
    work = frame.loc[:, REQUIRED_COLUMNS].copy()
    for name in ("event_id", "entity_id", "final_stratum"):
        if work[name].isna().any():
            raise Phase1BValidationError(f"{name} must be nonmissing")
    if work["event_id"].duplicated().any():
        raise Phase1BValidationError("event_id must be unique")
    for name in ("legitimate", "left_flag", "right_flag"):
        work[name] = _validate_binary(work[name], name)
    if not bool(work["legitimate"].eq(1).all()):
        raise Phase1BValidationError("Phase 1B fixtures contain legitimate audit events only")
    return work.sort_values(["entity_id", "event_id"], kind="mergesort").reset_index(drop=True)


def canonical_entities(frame: pd.DataFrame) -> tuple[Hashable, ...]:
    work = validate_fixture(frame)
    return tuple(sorted(work["entity_id"].unique().tolist(), key=lambda value: str(value)))


def materialize_entity_draw(frame: pd.DataFrame, draw: Sequence[Hashable]) -> pd.DataFrame:
    """Copy complete histories and assign unique identities to sampled instances."""
    work = validate_fixture(frame)
    available = set(work["entity_id"])
    blocks: list[pd.DataFrame] = []
    for sampled_instance, entity in enumerate(draw):
        if entity not in available:
            raise Phase1BValidationError(f"draw contains unknown entity {entity!r}")
        block = work.loc[work["entity_id"].eq(entity)].copy()
        block["source_entity_id"] = block["entity_id"]
        block["bootstrap_entity_id"] = [
            (sampled_instance, entity) for _ in range(len(block))
        ]
        block["bootstrap_event_id"] = [
            (sampled_instance, event_id) for event_id in block["event_id"]
        ]
        block["bootstrap_instance"] = sampled_instance
        blocks.append(block)
    if not blocks:
        raise Phase1BValidationError("entity draw must not be empty")
    output = pd.concat(blocks, ignore_index=True)
    if output["bootstrap_event_id"].duplicated().any():
        raise Phase1BValidationError("bootstrap event identities must be unique")
    return output


@lru_cache(maxsize=None)
def hypergeometric_probability(M: int, K: int, n: int, x: int) -> float:
    if any(type(value) is not int for value in (M, K, n, x)):
        raise Phase1BValidationError("hypergeometric inputs must be integers")
    if M < 0 or K < 0 or n < 0 or K > M or n > M or x < 0:
        raise Phase1BValidationError("invalid hypergeometric dimensions")
    if M == 0:
        return 1.0 if K == 0 and n == 0 and x == 0 else 0.0
    if x > n or x > K or K - x > M - n:
        return 0.0
    return float(math.comb(n, x) * math.comb(M - n, K - x) / math.comb(M, K))


def exact_repeat_probability(strata: Iterable[tuple[int, int, int]]) -> float:
    p0: list[float] = []
    p1: list[float] = []
    for M, K, n in strata:
        p0.append(hypergeometric_probability(M, K, n, 0))
        p1.append(hypergeometric_probability(M, K, n, 1))
    probability_zero = math.prod(p0)
    probability_one = sum(
        p1[index] * math.prod(p0[other] for other in range(len(p0)) if other != index)
        for index in range(len(p0))
    )
    probability = 1.0 - probability_zero - probability_one
    if probability < -1e-12 or probability > 1.0 + 1e-12:
        raise Phase1BValidationError("repeat probability is outside [0,1]")
    return min(1.0, max(0.0, float(probability)))


def model_statistic(
    materialized: pd.DataFrame,
    *,
    flag_column: str,
    exposure_min: int,
    exposure_max: int | None,
) -> ModelStatistic:
    if flag_column not in {"left_flag", "right_flag"}:
        raise Phase1BValidationError("flag column must identify one fixture model")
    if exposure_min < 1 or (exposure_max is not None and exposure_max < exposure_min):
        raise Phase1BValidationError("invalid exposure bounds")
    if not np.isfinite(materialized[flag_column].to_numpy(dtype=float)).all():
        raise Phase1BValidationError("flags must be finite")
    entity = (
        materialized.groupby("bootstrap_entity_id", sort=True)[flag_column]
        .agg(legitimate_exposure="size", false_positive_count="sum")
    )
    upper = True if exposure_max is None else entity["legitimate_exposure"].le(exposure_max)
    entity["eligible"] = entity["legitimate_exposure"].ge(exposure_min) & upper
    entity["repeat"] = entity["false_positive_count"].ge(2)
    eligible = entity.loc[entity["eligible"]]

    stratum = (
        materialized.groupby("final_stratum", sort=True)[flag_column]
        .agg(M_s="size", K_s="sum")
    )
    stratum_counts = tuple(
        (str(stratum_id), int(row.M_s), int(row.K_s))
        for stratum_id, row in stratum.iterrows()
    )
    if eligible.empty:
        return ModelStatistic(
            "NOT_ESTIMABLE", 0, 0, None, None, None, stratum_counts
        )

    observed = float(eligible["repeat"].mean())
    probabilities: list[float] = []
    for entity_id in eligible.index:
        entity_events = materialized.loc[
            materialized["bootstrap_entity_id"].map(lambda value: value == entity_id)
        ]
        strata: list[tuple[int, int, int]] = []
        per_entity_counts = entity_events["final_stratum"].value_counts()
        for stratum_id, row in stratum.iterrows():
            strata.append(
                (int(row.M_s), int(row.K_s), int(per_entity_counts.get(stratum_id, 0)))
            )
        probabilities.append(exact_repeat_probability(strata))
    reference = float(math.fsum(probabilities) / len(probabilities))
    return ModelStatistic(
        "ESTIMABLE",
        int(len(eligible)),
        int(eligible["repeat"].sum()),
        observed,
        reference,
        float((observed - reference) * 100.0),
        stratum_counts,
    )


def paired_statistic(
    frame: pd.DataFrame,
    draw: Sequence[Hashable],
    *,
    exposure_min: int,
    exposure_max: int | None,
) -> PairedStatistic:
    materialized = materialize_entity_draw(frame, draw)
    left = model_statistic(
        materialized,
        flag_column="left_flag",
        exposure_min=exposure_min,
        exposure_max=exposure_max,
    )
    right = model_statistic(
        materialized,
        flag_column="right_flag",
        exposure_min=exposure_min,
        exposure_max=exposure_max,
    )
    if left.status != "ESTIMABLE" or right.status != "ESTIMABLE":
        difference = None
    else:
        assert left.excess_percentage_points is not None
        assert right.excess_percentage_points is not None
        difference = float(left.excess_percentage_points - right.excess_percentage_points)
    return PairedStatistic(left, right, difference)


def brute_force_reference(
    materialized: pd.DataFrame,
    *,
    flag_column: str,
    exposure_min: int,
    exposure_max: int | None,
) -> float | None:
    """Enumerate every allocation preserving model-specific K_s in each stratum."""
    work = materialized.copy()
    entity_exposure = work.groupby("bootstrap_entity_id", sort=True).size()
    eligible_ids = [
        entity
        for entity, exposure in entity_exposure.items()
        if exposure >= exposure_min and (exposure_max is None or exposure <= exposure_max)
    ]
    if not eligible_ids:
        return None
    groups: list[tuple[np.ndarray, tuple[tuple[int, ...], ...]]] = []
    for _, stratum_frame in work.groupby("final_stratum", sort=True):
        positions = stratum_frame.index.to_numpy(dtype=int)
        K = int(stratum_frame[flag_column].sum())
        choices = tuple(combinations(range(len(positions)), K))
        groups.append((positions, choices))
    values: list[float] = []
    for allocation in product(*(choices for _, choices in groups)):
        flags = np.zeros(len(work), dtype=np.int8)
        for (positions, _), selected_local in zip(groups, allocation, strict=True):
            if selected_local:
                selected = positions[np.asarray(selected_local, dtype=int)]
                flags[selected] = 1
        candidate = work.assign(__allocated_flag=flags)
        counts = candidate.groupby("bootstrap_entity_id", sort=True)["__allocated_flag"].sum()
        count_lookup = counts.to_dict()
        repeated = [int(count_lookup[entity]) >= 2 for entity in eligible_ids]
        values.append(float(np.mean(repeated)))
    if not values:
        raise Phase1BValidationError("exhaustive allocation unexpectedly produced no values")
    return float(math.fsum(values) / len(values))


def enumerate_entity_bootstrap(
    frame: pd.DataFrame,
    *,
    exposure_min: int,
    exposure_max: int | None,
) -> tuple[tuple[tuple[Hashable, ...], PairedStatistic], ...]:
    entities = canonical_entities(frame)
    return tuple(
        (
            tuple(draw),
            paired_statistic(
                frame,
                draw,
                exposure_min=exposure_min,
                exposure_max=exposure_max,
            ),
        )
        for draw in product(entities, repeat=len(entities))
    )


def bootstrap_draws(
    entities: Sequence[Hashable], *, replicates: int, seed: int
) -> tuple[tuple[Hashable, ...], ...]:
    if replicates < 1:
        raise Phase1BValidationError("replicates must be positive")
    ordered = np.empty(len(entities), dtype=object)
    ordered[:] = tuple(entities)
    rng = np.random.Generator(np.random.PCG64(seed))
    return tuple(
        tuple(rng.choice(ordered, len(ordered), replace=True))
        for _ in range(replicates)
    )


def percentile_interval(
    values: Sequence[float], *, lower: float = 0.05, upper: float = 0.95
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < 1 or not np.isfinite(array).all():
        raise Phase1BValidationError("percentile input must be a finite nonempty vector")
    if not 0.0 <= lower < upper <= 1.0:
        raise Phase1BValidationError("invalid percentile probabilities")
    result = np.quantile(array, [lower, upper], method="linear")
    return float(result[0]), float(result[1])


def strict_equivalence(interval: tuple[float, float], margin: float) -> bool:
    low, high = interval
    if not all(math.isfinite(value) for value in (low, high, margin)) or margin <= 0:
        raise Phase1BValidationError("equivalence inputs must be finite and margin positive")
    return bool(low > -margin and high < margin)


def fixed_reference_translation(
    observed_difference_pp: float, left_reference: float, right_reference: float
) -> float:
    return float(observed_difference_pp + 100.0 * (right_reference - left_reference))
