"""Production-oriented fixed-decision paired entity bootstrap.

This module implements the post-confirmatory Phase 1B Alternative A exactly:
entities are resampled, complete legitimate-event histories and resolved strata
are fixed, model decisions are fixed, and analytical hypergeometric reference
expectations are recomputed in each bootstrap population.

It does not load FDH, fit models, select top-K events, or modify historical
artifacts.  The compact representation is a performance implementation of the
transparent full-history oracle validated separately in this package.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln


class RQ2EngineError(ValueError):
    """Input, numerical, or completed-replicate contract violation."""


@dataclass(frozen=True)
class CompiledAudit:
    entity_ids: tuple[Any, ...]
    stratum_ids: tuple[Any, ...]
    model_names: tuple[str, ...]
    exposure_min: int
    exposure_max: int | None
    exposures: np.ndarray
    eligible: np.ndarray
    opportunity_by_entity_stratum: sparse.csr_matrix
    flag_by_model_entity_stratum: tuple[sparse.csr_matrix, ...]
    repeat_by_model_entity: np.ndarray
    eligible_entity_indices: np.ndarray
    eligible_stratum_indices: np.ndarray
    eligible_stratum_opportunities: np.ndarray
    canonical_input_sha256: str


@dataclass(frozen=True)
class ModelVectorStatistic:
    status: str
    eligible_entity_count: int
    observed: np.ndarray
    reference: np.ndarray
    excess_pp: np.ndarray


@dataclass(frozen=True)
class BootstrapOutput:
    model_names: tuple[str, ...]
    pair_names: tuple[str, ...]
    multiplicities: np.ndarray
    eligible_counts: np.ndarray
    observed: np.ndarray
    reference: np.ndarray
    excess_pp: np.ndarray
    paired_differences_pp: np.ndarray
    point_excess_pp: np.ndarray
    point_pair_differences_pp: np.ndarray
    pair_results: tuple[dict[str, Any], ...]


def _validate_sortable(values: Iterable[Any], name: str) -> tuple[Any, ...]:
    items = tuple(values)
    if not items:
        raise RQ2EngineError(f"{name} must not be empty")
    if any(pd.isna(value) for value in items):
        raise RQ2EngineError(f"{name} must be nonmissing")
    types = {type(value) for value in items}
    if len(types) != 1:
        raise RQ2EngineError(f"{name} must have one consistently sortable type")
    try:
        ordered = tuple(sorted(items))
    except TypeError as error:
        raise RQ2EngineError(f"{name} must be consistently sortable") from error
    return ordered


def _strict_binary(values: pd.Series, name: str) -> np.ndarray:
    output = np.empty(len(values), dtype=np.int8)
    for index, value in enumerate(values.tolist()):
        if isinstance(value, (bool, np.bool_)):
            output[index] = int(value)
        elif isinstance(value, (int, np.integer)) and int(value) in (0, 1):
            output[index] = int(value)
        else:
            raise RQ2EngineError(f"{name} must contain only binary 0/1 values")
    return output


def _canonical_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    payload = frame.loc[:, list(columns)].to_csv(
        index=False, lineterminator="\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compile_audit(
    events: pd.DataFrame,
    *,
    entity_col: str,
    event_id_col: str,
    final_stratum_col: str,
    model_flag_columns: Mapping[str, str],
    exposure_min: int,
    exposure_max: int | None,
    all_entity_ids: Sequence[Any] | None = None,
) -> CompiledAudit:
    """Compile legitimate event histories into compact sufficient statistics."""
    if not isinstance(events, pd.DataFrame) or events.empty:
        raise RQ2EngineError("events must be a nonempty dataframe")
    if exposure_min < 1 or (exposure_max is not None and exposure_max < exposure_min):
        raise RQ2EngineError("invalid exposure bounds")
    if not model_flag_columns:
        raise RQ2EngineError("at least one model flag column is required")
    model_names = tuple(model_flag_columns)
    if len(model_names) != len(set(model_names)):
        raise RQ2EngineError("model names must be unique")
    required = {entity_col, event_id_col, final_stratum_col, *model_flag_columns.values()}
    missing = required - set(events.columns)
    if missing:
        raise RQ2EngineError(f"missing columns: {sorted(missing)}")
    work = events.loc[:, [entity_col, event_id_col, final_stratum_col, *model_flag_columns.values()]].copy()
    for column in (entity_col, event_id_col, final_stratum_col):
        if work[column].isna().any():
            raise RQ2EngineError(f"{column} must be nonmissing")
    if work[event_id_col].duplicated().any():
        raise RQ2EngineError("event IDs must be unique")

    observed_entities = _validate_sortable(work[entity_col].unique().tolist(), entity_col)
    if all_entity_ids is None:
        entity_ids = observed_entities
    else:
        if len(all_entity_ids) != len(set(all_entity_ids)):
            raise RQ2EngineError("all_entity_ids must be unique")
        entity_ids = _validate_sortable(tuple(all_entity_ids), "all_entity_ids")
        if not set(observed_entities).issubset(set(entity_ids)):
            raise RQ2EngineError("events contain entities absent from all_entity_ids")
    stratum_ids = _validate_sortable(work[final_stratum_col].unique().tolist(), final_stratum_col)
    _validate_sortable(work[event_id_col].tolist(), event_id_col)
    work = work.sort_values(
        [entity_col, final_stratum_col, event_id_col], kind="mergesort"
    ).reset_index(drop=True)

    entity_lookup = {value: index for index, value in enumerate(entity_ids)}
    stratum_lookup = {value: index for index, value in enumerate(stratum_ids)}
    entity_index = work[entity_col].map(entity_lookup).to_numpy(dtype=np.int64)
    stratum_index = work[final_stratum_col].map(stratum_lookup).to_numpy(dtype=np.int64)
    entity_count = len(entity_ids)
    stratum_count = len(stratum_ids)
    opportunity = sparse.coo_matrix(
        (np.ones(len(work), dtype=np.int32), (entity_index, stratum_index)),
        shape=(entity_count, stratum_count),
        dtype=np.int32,
    ).tocsr()
    opportunity.sum_duplicates()
    exposures = np.asarray(opportunity.sum(axis=1)).ravel().astype(np.int32)
    eligible = exposures >= exposure_min
    if exposure_max is not None:
        eligible &= exposures <= exposure_max

    flag_matrices: list[sparse.csr_matrix] = []
    repeat_rows: list[np.ndarray] = []
    canonical_columns = [entity_col, event_id_col, final_stratum_col]
    for model_name, column in model_flag_columns.items():
        values = _strict_binary(work[column], column)
        matrix = sparse.coo_matrix(
            (values, (entity_index, stratum_index)),
            shape=(entity_count, stratum_count),
            dtype=np.int32,
        ).tocsr()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        if (matrix.data < 0).any() or np.any(matrix.data > opportunity[matrix.nonzero()]):
            raise RQ2EngineError(f"invalid aggregated flags for {model_name}")
        flag_matrices.append(matrix)
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        repeat_rows.append(totals >= 2)
        canonical_columns.append(column)

    eligible_indices = np.flatnonzero(eligible).astype(np.int64)
    if len(eligible_indices):
        row_counts = np.diff(opportunity.indptr)[eligible_indices]
        width = int(row_counts.max())
        dense_strata = np.full((len(eligible_indices), width), -1, dtype=np.int32)
        dense_n = np.zeros((len(eligible_indices), width), dtype=np.int32)
        for output_row, source_row in enumerate(eligible_indices):
            start, stop = opportunity.indptr[source_row : source_row + 2]
            count = stop - start
            dense_strata[output_row, :count] = opportunity.indices[start:stop]
            dense_n[output_row, :count] = opportunity.data[start:stop]
    else:
        dense_strata = np.empty((0, 0), dtype=np.int32)
        dense_n = np.empty((0, 0), dtype=np.int32)

    return CompiledAudit(
        entity_ids=entity_ids,
        stratum_ids=stratum_ids,
        model_names=model_names,
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        exposures=exposures,
        eligible=eligible,
        opportunity_by_entity_stratum=opportunity,
        flag_by_model_entity_stratum=tuple(flag_matrices),
        repeat_by_model_entity=np.asarray(repeat_rows, dtype=bool),
        eligible_entity_indices=eligible_indices,
        eligible_stratum_indices=dense_strata,
        eligible_stratum_opportunities=dense_n,
        canonical_input_sha256=_canonical_hash(work, canonical_columns),
    )


def _log_choose(total: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    result = np.full(np.broadcast_shapes(total.shape, chosen.shape), -np.inf, dtype=float)
    total_b, chosen_b = np.broadcast_arrays(total, chosen)
    valid = (total_b >= 0) & (chosen_b >= 0) & (chosen_b <= total_b)
    if np.any(valid):
        n = total_b[valid].astype(float)
        k = chosen_b[valid].astype(float)
        result[valid] = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    return result


def hypergeom_zero_one_vectorized(
    M: np.ndarray, K: np.ndarray, n: np.ndarray, valid_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical P(X=0), P(X=1) for vectorized hypergeometric cells."""
    M, K, n = np.broadcast_arrays(
        np.asarray(M, dtype=np.int64),
        np.asarray(K, dtype=np.int64),
        np.asarray(n, dtype=np.int64),
    )
    active = np.ones(M.shape, dtype=bool) if valid_mask is None else np.broadcast_to(valid_mask, M.shape)
    invalid = active & ((M < 0) | (K < 0) | (n < 0) | (K > M) | (n > M))
    if np.any(invalid):
        raise RQ2EngineError("invalid hypergeometric dimensions")
    denominator = _log_choose(M, n)
    p0 = np.zeros(M.shape, dtype=float)
    zero_valid = active & (n <= M - K)
    p0[zero_valid] = np.exp(
        _log_choose(M - K, n)[zero_valid] - denominator[zero_valid]
    )
    p1 = np.zeros(M.shape, dtype=float)
    one_valid = active & (n >= 1) & (K >= 1) & ((n - 1) <= (M - K))
    if np.any(one_valid):
        p1[one_valid] = np.exp(
            np.log(K[one_valid].astype(float))
            + _log_choose(M - K, n - 1)[one_valid]
            - denominator[one_valid]
        )
    p0[~active] = 1.0
    p1[~active] = 0.0
    if np.any(~np.isfinite(p0)) or np.any(~np.isfinite(p1)):
        raise RQ2EngineError("nonfinite hypergeometric probability")
    tolerance = 1e-11
    if np.any(p0 < -tolerance) or np.any(p1 < -tolerance) or np.any(p0 > 1 + tolerance) or np.any(p1 > 1 + tolerance):
        raise RQ2EngineError("hypergeometric probability outside [0,1]")
    return np.clip(p0, 0.0, 1.0), np.clip(p1, 0.0, 1.0)


def _reference_probabilities(
    compiled: CompiledAudit, M: np.ndarray, K: np.ndarray, active_entities: np.ndarray
) -> np.ndarray:
    if not len(compiled.eligible_entity_indices):
        return np.empty(0, dtype=float)
    strata = compiled.eligible_stratum_indices
    valid = (strata >= 0) & np.asarray(active_entities, dtype=bool)[:, None]
    safe_strata = np.where(valid, strata, 0)
    cell_M = M[safe_strata]
    cell_K = K[safe_strata]
    cell_n = compiled.eligible_stratum_opportunities
    p0, p1 = hypergeom_zero_one_vectorized(cell_M, cell_K, cell_n, valid)
    total0 = np.ones(len(strata), dtype=float)
    total1 = np.zeros(len(strata), dtype=float)
    for column in range(strata.shape[1]):
        next1 = total1 * p0[:, column] + total0 * p1[:, column]
        total0 *= p0[:, column]
        total1 = next1
    repeated = 1.0 - total0 - total1
    tolerance = 1e-10
    if np.any(repeated < -tolerance) or np.any(repeated > 1 + tolerance):
        raise RQ2EngineError("entity repeat probability outside [0,1]")
    return np.clip(repeated, 0.0, 1.0)


def statistic_for_multiplicity(
    compiled: CompiledAudit, multiplicity: np.ndarray
) -> ModelVectorStatistic:
    weights = np.asarray(multiplicity)
    if weights.shape != (len(compiled.entity_ids),):
        raise RQ2EngineError("multiplicity has the wrong shape")
    if not np.issubdtype(weights.dtype, np.integer) or np.any(weights < 0):
        raise RQ2EngineError("multiplicity must contain nonnegative integers")
    weights = weights.astype(np.int64, copy=False)
    eligible_count = int(weights @ compiled.eligible.astype(np.int64))
    model_count = len(compiled.model_names)
    if eligible_count == 0:
        empty = np.full(model_count, np.nan, dtype=float)
        return ModelVectorStatistic("NOT_ESTIMABLE", 0, empty, empty.copy(), empty.copy())
    M = np.asarray(compiled.opportunity_by_entity_stratum.T @ weights).ravel().astype(np.int64)
    observed = np.empty(model_count, dtype=float)
    reference = np.empty(model_count, dtype=float)
    eligible_weights = weights[compiled.eligible_entity_indices].astype(float)
    for model_index, flag_matrix in enumerate(compiled.flag_by_model_entity_stratum):
        K = np.asarray(flag_matrix.T @ weights).ravel().astype(np.int64)
        if np.any(K < 0) or np.any(K > M):
            raise RQ2EngineError("replicate stratum flag count is invalid")
        numerator = int(weights @ (
            compiled.repeat_by_model_entity[model_index] & compiled.eligible
        ).astype(np.int64))
        observed[model_index] = numerator / eligible_count
        probabilities = _reference_probabilities(
            compiled, M, K, eligible_weights > 0
        )
        reference[model_index] = float(eligible_weights @ probabilities / eligible_count)
    excess = 100.0 * (observed - reference)
    if not np.isfinite(observed).all() or not np.isfinite(reference).all() or not np.isfinite(excess).all():
        raise RQ2EngineError("completed model statistic is nonfinite")
    return ModelVectorStatistic("ESTIMABLE", eligible_count, observed, reference, excess)


def generate_multiplicities(
    entity_count: int, *, replicates: int, seed: int
) -> np.ndarray:
    if entity_count < 1 or replicates < 1:
        raise RQ2EngineError("entity_count and replicates must be positive")
    ordered = np.arange(entity_count, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    output = np.zeros((replicates, entity_count), dtype=np.uint16)
    for replicate in range(replicates):
        draw = rng.choice(ordered, entity_count, replace=True)
        counts = np.bincount(draw, minlength=entity_count)
        if counts.max() > np.iinfo(np.uint16).max:
            raise RQ2EngineError("entity multiplicity exceeds uint16 storage")
        output[replicate] = counts.astype(np.uint16)
    if not np.all(output.sum(axis=1, dtype=np.uint64) == entity_count):
        raise RQ2EngineError("bootstrap draw size mismatch")
    return output


def strict_equivalence(interval: tuple[float, float], margin: float) -> bool:
    low, high = interval
    if not math.isfinite(low) or not math.isfinite(high) or not math.isfinite(margin) or margin <= 0:
        raise RQ2EngineError("invalid equivalence inputs")
    return bool(low > -margin and high < margin)


def run_bootstrap(
    compiled: CompiledAudit,
    *,
    pairs: Sequence[tuple[str, str]],
    replicates: int = 2000,
    seed: int = 2026091602,
    margins_pp: Sequence[float] = (0.82, 0.50, 0.75, 1.00),
    multiplicities: np.ndarray | None = None,
) -> BootstrapOutput:
    lookup = {name: index for index, name in enumerate(compiled.model_names)}
    pair_indices: list[tuple[int, int]] = []
    pair_names: list[str] = []
    for left, right in pairs:
        if left not in lookup or right not in lookup:
            raise RQ2EngineError(f"unknown pair: {left}, {right}")
        pair_indices.append((lookup[left], lookup[right]))
        pair_names.append(f"{left}__minus__{right}")
    draws = (
        generate_multiplicities(len(compiled.entity_ids), replicates=replicates, seed=seed)
        if multiplicities is None
        else np.asarray(multiplicities)
    )
    if draws.shape != (replicates, len(compiled.entity_ids)):
        raise RQ2EngineError("multiplicity matrix has the wrong shape")

    model_count = len(compiled.model_names)
    observed = np.full((replicates, model_count), np.nan, dtype=float)
    reference = np.full_like(observed, np.nan)
    excess = np.full_like(observed, np.nan)
    eligible_counts = np.zeros(replicates, dtype=np.int32)
    for replicate in range(replicates):
        result = statistic_for_multiplicity(compiled, draws[replicate])
        eligible_counts[replicate] = result.eligible_entity_count
        if result.status == "ESTIMABLE":
            observed[replicate] = result.observed
            reference[replicate] = result.reference
            excess[replicate] = result.excess_pp

    point = statistic_for_multiplicity(
        compiled, np.ones(len(compiled.entity_ids), dtype=np.int64)
    )
    point_excess = point.excess_pp
    pair_differences = np.full((replicates, len(pair_indices)), np.nan, dtype=float)
    point_pair = np.full(len(pair_indices), np.nan, dtype=float)
    pair_results: list[dict[str, Any]] = []
    for pair_index, ((left_index, right_index), pair_name) in enumerate(
        zip(pair_indices, pair_names, strict=True)
    ):
        pair_differences[:, pair_index] = excess[:, left_index] - excess[:, right_index]
        if point.status == "ESTIMABLE":
            point_pair[pair_index] = point_excess[left_index] - point_excess[right_index]
        finite = np.isfinite(pair_differences[:, pair_index])
        if not finite.all():
            pair_results.append({
                "pair": pair_name,
                "status": "NOT_ESTIMABLE_BOOTSTRAP",
                "reason": "at_least_one_zero_eligible_replicate",
                "not_estimable_replicates": int((~finite).sum()),
                "point_difference_pp": None if not np.isfinite(point_pair[pair_index]) else float(point_pair[pair_index]),
                "interval_90_pp": None,
                "equivalence": None,
            })
            continue
        interval_values = np.quantile(
            pair_differences[:, pair_index], [0.05, 0.95], method="linear"
        )
        interval = (float(interval_values[0]), float(interval_values[1]))
        pair_results.append({
            "pair": pair_name,
            "status": "ESTIMABLE",
            "point_difference_pp": float(point_pair[pair_index]),
            "interval_90_pp": list(interval),
            "equivalence": {
                f"margin_{margin:.2f}_pp": strict_equivalence(interval, float(margin))
                for margin in margins_pp
            },
        })
    return BootstrapOutput(
        model_names=compiled.model_names,
        pair_names=tuple(pair_names),
        multiplicities=draws,
        eligible_counts=eligible_counts,
        observed=observed,
        reference=reference,
        excess_pp=excess,
        paired_differences_pp=pair_differences,
        point_excess_pp=point_excess,
        point_pair_differences_pp=point_pair,
        pair_results=tuple(pair_results),
    )


def frozen_rq2_pairs() -> tuple[tuple[str, str], ...]:
    configurations = ("LGBM-Base", "LGBM-Small", "LGBM-Large")
    seeds = (20260916, 101, 202, 303)
    names = lambda configuration, seed: f"{configuration}__seed_{seed}"
    within: list[tuple[str, str]] = []
    for configuration in configurations:
        for left_index in range(len(seeds)):
            for right_index in range(left_index + 1, len(seeds)):
                within.append((
                    names(configuration, seeds[left_index]),
                    names(configuration, seeds[right_index]),
                ))
    between: list[tuple[str, str]] = []
    for left_index in range(len(configurations)):
        for right_index in range(left_index + 1, len(configurations)):
            for seed in seeds:
                between.append((
                    names(configurations[left_index], seed),
                    names(configurations[right_index], seed),
                ))
    result = tuple(within + between)
    if len(result) != 30:
        raise AssertionError("frozen pair registry must contain 30 pairs")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def serialize_bootstrap(
    output: BootstrapOutput,
    directory: Path,
    *,
    input_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Write new non-overwriting output with arrays, provenance, and hashes."""
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite {directory}")
    directory.mkdir(parents=True)
    np.savez_compressed(
        directory / "bootstrap_arrays.npz",
        multiplicities=output.multiplicities,
        eligible_counts=output.eligible_counts,
        observed=output.observed,
        reference=output.reference,
        excess_pp=output.excess_pp,
        paired_differences_pp=output.paired_differences_pp,
        point_excess_pp=output.point_excess_pp,
        point_pair_differences_pp=output.point_pair_differences_pp,
        model_names=np.asarray(output.model_names, dtype=str),
        pair_names=np.asarray(output.pair_names, dtype=str),
    )
    summary = {
        "schema": "persistence_rq2_entity_superpopulation_sensitivity_v1",
        "classification": "POST_CONFIRMATORY_SENSITIVITY",
        "input_provenance": dict(input_provenance),
        "model_names": list(output.model_names),
        "pair_results": list(output.pair_results),
        "array_file": "bootstrap_arrays.npz",
    }
    (directory / "results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest: list[dict[str, Any]] = []
    for path in sorted(item for item in directory.iterdir() if item.is_file()):
        manifest.append({
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    (directory / "SHA256SUMS.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
