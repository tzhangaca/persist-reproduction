"""Experimental exact-RNG acceleration of frozen fixed-count context reference.

This is a scientific *implementation* optimization, NOT a replacement estimand.
It preserves the original group iteration order and calls
rng.permutation(original[group]) once per stratum per replicate, just as the
frozen source does; only the per-draw pandas groupby persistence statistic is
replaced with a precomputed integer-code accumulation.

PRIVATE / not wired into formal FDH runner. A full real-data parity check is
required before changing the research execution adapter.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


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
