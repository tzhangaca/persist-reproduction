"""Slow, independently structured full-history correctness oracle."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


def hypergeom(M: int, K: int, n: int, x: int) -> float:
    if x < 0 or x > n or x > K or K - x > M - n:
        return 0.0
    return math.comb(n, x) * math.comb(M - n, K - x) / math.comb(M, K)


def repeat_probability(cells: Sequence[tuple[int, int, int]]) -> float:
    distribution = np.array([1.0, 0.0])
    for M, K, n in cells:
        p0 = hypergeom(M, K, n, 0)
        p1 = hypergeom(M, K, n, 1)
        distribution = np.array([
            distribution[0] * p0,
            distribution[1] * p0 + distribution[0] * p1,
        ])
    return float(1.0 - distribution.sum())


def materialize(
    events: pd.DataFrame,
    *,
    entity_col: str,
    event_id_col: str,
    draw: Sequence[Any],
) -> pd.DataFrame:
    blocks: list[pd.DataFrame] = []
    for instance, entity in enumerate(draw):
        block = events.loc[events[entity_col].eq(entity)].copy()
        block["__bootstrap_entity__"] = [(instance, entity)] * len(block)
        block["__bootstrap_event__"] = [
            (instance, event_id) for event_id in block[event_id_col]
        ]
        blocks.append(block)
    output = pd.concat(blocks, ignore_index=True) if blocks else events.iloc[0:0].copy()
    if len(output) and output["__bootstrap_event__"].duplicated().any():
        raise AssertionError("oracle bootstrap event IDs are not unique")
    return output


def oracle_statistic(
    events: pd.DataFrame,
    *,
    draw: Sequence[Any],
    entity_col: str,
    event_id_col: str,
    final_stratum_col: str,
    model_flag_columns: Mapping[str, str],
    exposure_min: int,
    exposure_max: int | None,
) -> dict[str, Any]:
    frame = materialize(
        events, entity_col=entity_col, event_id_col=event_id_col, draw=draw
    )
    exposure = frame.groupby("__bootstrap_entity__", sort=True).size()
    eligible = exposure.ge(exposure_min)
    if exposure_max is not None:
        eligible &= exposure.le(exposure_max)
    eligible_ids = exposure.index[eligible].tolist()
    if not eligible_ids:
        return {"status": "NOT_ESTIMABLE", "eligible_count": 0, "models": {}}
    result: dict[str, Any] = {}
    grouped_strata = tuple(frame.groupby(final_stratum_col, sort=True))
    for model, flag_col in model_flag_columns.items():
        counts = frame.groupby("__bootstrap_entity__", sort=True)[flag_col].sum()
        observed = float((counts.loc[eligible_ids] >= 2).mean())
        probabilities: list[float] = []
        for entity in eligible_ids:
            cells: list[tuple[int, int, int]] = []
            for _, stratum in grouped_strata:
                cells.append((
                    len(stratum),
                    int(stratum[flag_col].sum()),
                    int(stratum["__bootstrap_entity__"].map(lambda value: value == entity).sum()),
                ))
            probabilities.append(repeat_probability(cells))
        reference = math.fsum(probabilities) / len(probabilities)
        result[model] = {
            "observed": observed,
            "reference": reference,
            "excess_pp": 100.0 * (observed - reference),
        }
    return {
        "status": "ESTIMABLE",
        "eligible_count": len(eligible_ids),
        "models": result,
    }
