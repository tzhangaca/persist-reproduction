"""Stage 21 accelerated kernels for the FROZEN RQ1/RQ2 statistics (PRIVATE).

Implementation optimizations only; the estimands are the frozen ones:

* ``fast_frozen_null_reference`` is copied VERBATIM (body unchanged) from
  Stage 17 ``tools/fast_null_prototype.py``
  (SHA-256 f3ad7fc3b1891b8f094c04b1e5590787da2ecf15ba2e58aa1145378708aae06f).
  It preserves the frozen stratum iteration order and calls
  ``rng.permutation(original[group])`` once per stratum per replicate exactly
  as frozen ``null_reference.simulate_context_reference``.

* ``fast_frozen_rq2_bootstrap_indexed`` is derived from Stage 17
  ``tools/fast_rq2_prototype.py``
  (SHA-256 331783d23f18898ecb1f49b2fb7a2de028aa5dad4428233bd9430e66ebdde909).
  It performs the IDENTICAL ``rng.choice(entities_object_array, n, replace=True)``
  call as frozen ``bootstrap.paired_entity_bootstrap_difference`` and the same
  ``proportion * 100`` statistic. The only change: instead of retaining tuples
  of entity objects it records the exact position of every drawn entity in a
  (replicates x n_entities) integer matrix, from which the frozen ID draws are
  rebuilt exactly (``entities[positions]``).

Neither kernel may be used for a real run unless a Stage 21 full-2000-replicate
parity receipt (``reports/KERNEL_PARITY_RECEIPT.json``) matching this file's
SHA-256 is present. See ``stage21_parity.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STAGE17_NULL_SOURCE_SHA256 = 'f3ad7fc3b1891b8f094c04b1e5590787da2ecf15ba2e58aa1145378708aae06f'
STAGE17_RQ2_SOURCE_SHA256 = '331783d23f18898ecb1f49b2fb7a2de028aa5dad4428233bd9430e66ebdde909'


# --- RQ1: verbatim Stage 17 body -------------------------------------------
def fast_frozen_null_reference(
    frame: pd.DataFrame, *, stratum_column: str, false_positive_column: str,
    entity_column: str, legitimate_column: str, exposure_min: int,
    exposure_max: int | None, minimum_false_positives: int,
    replicates: int, rng_seed: int,
):
    from fp_persistence.config import ConfigurationError
    from fp_persistence.schema import NullReference

    working = frame.reset_index(drop=True)
    if working[stratum_column].isna().any():
        raise ConfigurationError("Every row must have a final resolved stratum")
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    # Preserve the frozen group ordering and positional array exactly.
    positions = [index.to_numpy() for index in working.groupby(stratum_column).groups.values()]
    original = working[false_positive_column].to_numpy(copy=True)
    # Frozen persistence only aggregates legitimate rows.
    legitimate = working[legitimate_column].astype(bool).to_numpy()
    relevant = working.loc[legitimate, entity_column]
    if relevant.empty:
        raise ValueError("Expected eligible population for fast null reference")
    codes = relevant.groupby(relevant, dropna=False, sort=True).ngroup().to_numpy(dtype=np.intp)
    n_entities = int(codes.max()) + 1
    exposures = np.bincount(codes, minlength=n_entities)
    eligible = exposures >= exposure_min
    if exposure_max is not None:
        eligible &= exposures <= exposure_max
    denominator = int(eligible.sum())
    if denominator == 0:
        raise ValueError("Expected positive eligible denominator")
    rng = np.random.default_rng(rng_seed)
    statistics = []
    for _ in range(replicates):
        reassigned = original.copy()
        for group in positions:
            reassigned[group] = rng.permutation(original[group])
        counts = np.bincount(codes, weights=reassigned[legitimate], minlength=n_entities)
        numerator = int(np.count_nonzero(eligible & (counts >= minimum_false_positives)))
        statistics.append(float(numerator / denominator))
    values = np.asarray(statistics)
    interval = tuple(float(x) for x in np.quantile(values, [0.025, 0.975]))
    return NullReference(tuple(statistics), float(values.mean()), interval)


# --- RQ2: Stage 17 derivative with exact position matrix -------------------
@dataclass(frozen=True)
class IndexedBootstrap:
    differences: np.ndarray      # float64, shape (replicates,)
    estimate: float
    interval: tuple[float, float]
    entities: np.ndarray         # frozen-ordered object array
    positions: np.ndarray        # uint16/int32, shape (replicates, n_entities)


def fast_frozen_rq2_bootstrap_indexed(
    left: pd.DataFrame, right: pd.DataFrame, *, entity_column: str,
    replicates: int, rng_seed: int, ci_level: float = 0.90,
) -> IndexedBootstrap:
    """Same paired draws and same ``proportion * 100`` statistic as frozen RQ2."""
    from rng_replay import index_dtype, position_map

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
    left_rows = left.set_index(entity_column).loc[ordered_entities]
    right_rows = right.set_index(entity_column).loc[ordered_entities]
    l_eligible = left_rows['eligible'].to_numpy(dtype=bool)
    l_repeat = left_rows['repeat_fp'].to_numpy(dtype=bool)
    r_eligible = right_rows['eligible'].to_numpy(dtype=bool)
    r_repeat = right_rows['repeat_fp'].to_numpy(dtype=bool)
    position = position_map(entities)
    n = len(entities)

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
    differences = np.empty(replicates, dtype=np.float64)
    positions = np.empty((replicates, n), dtype=index_dtype(n))
    for b in range(replicates):
        draw = rng.choice(entities, len(entities), replace=True)
        sampled = np.fromiter((position[entry] for entry in draw), count=n, dtype=np.intp)
        positions[b] = sampled
        differences[b] = statistic(l_eligible, l_repeat, sampled) - statistic(r_eligible, r_repeat, sampled)
    tail = (1.0 - ci_level) / 2
    # Frozen passes a Python list of floats to np.quantile; pass the same.
    interval = tuple(float(x) for x in np.quantile(differences.tolist(), [tail, 1 - tail]))
    return IndexedBootstrap(differences, float(original_estimate), interval, entities, positions)
