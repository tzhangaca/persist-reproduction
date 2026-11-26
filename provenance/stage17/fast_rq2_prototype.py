"""PRIVATE performance prototype, not authorized for frozen FDH execution.

Proposed faster implementation of the exact *frozen RQ2 summary statistic*.
Uses the same np.random.Generator.choice calls and entity ordering as the frozen
fp_persistence.bootstrap.paired_entity_bootstrap_difference. Requires the
validated one-row-per-entity outputs of compute_repeat_fp_by_entity and the
specific statistic compute_persistence_summary(frame).proportion * 100.

DO NOT substitute this for frozen calculation without identical-environment
frozen-versus-prototype numeric tests and provenance review on legitimate inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fast_frozen_rq2_bootstrap(
    left: pd.DataFrame, right: pd.DataFrame, *, entity_column: str,
    replicates: int, rng_seed: int, ci_level: float = 0.90,
    retain_draws: bool = True,
):
    """Compute same paired draws and same sample proportion * 100 statistic."""
    from fp_persistence.schema import BootstrapResult

    if replicates <= 0:
        raise ValueError('replicates must be positive')
    for frame in (left, right):
        if not {entity_column, 'eligible', 'repeat_fp'}.issubset(frame.columns):
            raise ValueError('frozen entity-summary columns missing')
        if frame[entity_column].isna().any() or frame[entity_column].duplicated().any():
            raise ValueError('requires one nonmissing row per entity')
        for col in ('eligible', 'repeat_fp'):
            if frame[col].dtype != bool:
                raise ValueError(f'requires boolean frozen summary field {col}')
    if set(left[entity_column]) != set(right[entity_column]):
        raise ValueError('paired inputs must contain same entity IDs')
    ordered_entities = sorted(set(left[entity_column]), key=str)
    if not ordered_entities:
        raise ValueError('empty entity set')
    entities = np.empty(len(ordered_entities), dtype=object)
    entities[:] = ordered_entities
    # The frozen function sorts by str and samples this object array.
    # Reindex the precomputed row-level summary to that SAME ordering.
    left_rows = left.set_index(entity_column).loc[ordered_entities]
    right_rows = right.set_index(entity_column).loc[ordered_entities]
    l_eligible = left_rows['eligible'].to_numpy(dtype=bool)
    l_repeat = left_rows['repeat_fp'].to_numpy(dtype=bool)
    r_eligible = right_rows['eligible'].to_numpy(dtype=bool)
    r_repeat = right_rows['repeat_fp'].to_numpy(dtype=bool)
    position = {key: i for i, key in enumerate(ordered_entities)}

    def statistic(e: np.ndarray, r: np.ndarray, indices: np.ndarray | None = None) -> float:
        if indices is not None:
            e = e[indices]
            r = r[indices]
        denom = int(e.sum())
        numer = int((e & r).sum())
        proportion = numer / denom if denom else float('nan')
        return proportion * 100

    original_estimate = statistic(l_eligible, l_repeat) - statistic(r_eligible, r_repeat)
    rng = np.random.default_rng(rng_seed)
    differences = []
    draws = []
    for _ in range(replicates):
        draw = rng.choice(entities, len(entities), replace=True)
        if retain_draws:
            draws.append(tuple(draw))
        sampled = np.fromiter((position[entry] for entry in draw), count=len(draw), dtype=np.intp)
        differences.append(statistic(l_eligible, l_repeat, sampled) - statistic(r_eligible, r_repeat, sampled))
    tail = (1.0 - ci_level) / 2
    interval = tuple(float(x) for x in np.quantile(differences, [tail, 1 - tail]))
    return BootstrapResult(tuple(differences), float(original_estimate), interval,
                           tuple(draws) if retain_draws else ())
