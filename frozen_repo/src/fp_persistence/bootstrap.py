"""Paired entity-level bootstrap."""

from collections.abc import Callable
from typing import Hashable

import numpy as np
import pandas as pd

from .schema import BootstrapResult


def paired_entity_bootstrap_difference(
    left: pd.DataFrame, right: pd.DataFrame, *, entity_column: str,
    statistic: Callable[[pd.DataFrame], float], replicates: int, rng_seed: int,
    ci_level: float = 0.90,
) -> BootstrapResult:
    """Resample entities with replacement using identical paired draws."""
    left_ids, right_ids = set(left[entity_column]), set(right[entity_column])
    if left_ids != right_ids:
        raise ValueError("Paired inputs must contain the same entities")
    ordered_entities = sorted(left_ids, key=str)
    entities = np.empty(len(ordered_entities), dtype=object)
    entities[:] = ordered_entities
    rng = np.random.default_rng(rng_seed)

    def materialize(source: pd.DataFrame, draw: np.ndarray) -> pd.DataFrame:
        blocks: list[pd.DataFrame] = []
        for sampled_instance, entity in enumerate(draw):
            block = source.loc[source[entity_column] == entity].copy()
            block["__sampled_entity_instance__"] = sampled_instance
            blocks.append(block)
        return pd.concat(blocks, ignore_index=True)

    differences: list[float] = []
    draws: list[tuple[Hashable, ...]] = []
    for _ in range(replicates):
        draw = rng.choice(entities, len(entities), replace=True)
        draws.append(tuple(draw))
        differences.append(statistic(materialize(left, draw)) - statistic(materialize(right, draw)))
    tail = (1.0 - ci_level) / 2
    interval = tuple(float(x) for x in np.quantile(differences, [tail, 1 - tail]))
    return BootstrapResult(tuple(differences), float(statistic(left) - statistic(right)), interval, tuple(draws))
