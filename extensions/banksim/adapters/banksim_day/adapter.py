"""Leakage-safe, day-level BankSim adaptation frozen before model outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = (
    "step", "customer", "age", "gender", "zipcodeOri", "merchant",
    "zipMerchant", "category", "amount", "fraud",
)
NUMERIC_FEATURES = ("amount",)
CATEGORICAL_FEATURES = ("age", "gender", "zipcodeOri", "zipMerchant", "category")
FEATURE_EXCLUSIONS = ("source_event_id", "step", "customer", "merchant", "fraud")


@dataclass(frozen=True)
class BankSimSplit:
    training: pd.DataFrame
    validation: pd.DataFrame
    audit: pd.DataFrame
    training_steps: tuple[int, int]
    validation_steps: tuple[int, int]
    audit_steps: tuple[int, int]


def load_banksim(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if tuple(frame.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"SCHEMA_MISMATCH: {tuple(frame.columns)!r}")
    if frame.isna().any().any():
        raise ValueError("CORE_FIELD_MISSING")
    frame.insert(0, "source_event_id", np.arange(len(frame), dtype=np.int64))
    frame["step"] = pd.to_numeric(frame["step"], errors="raise")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="raise")
    frame["fraud"] = pd.to_numeric(frame["fraud"], errors="raise")
    if not np.equal(frame["step"], frame["step"].astype("int64")).all():
        raise ValueError("step must be integer-like")
    frame["step"] = frame["step"].astype("int64")
    if set(frame["fraud"].unique()) != {0, 1}:
        raise ValueError("LABEL_INVALID")
    frame["fraud"] = frame["fraud"].astype("int8")
    if frame["source_event_id"].isna().any() or frame["source_event_id"].duplicated().any():
        raise ValueError("EVENT_ID_INVALID")
    return frame


def make_step_split(frame: pd.DataFrame) -> BankSimSplit:
    min_step, max_step = int(frame["step"].min()), int(frame["step"].max())
    audit_start = max_step - 30
    validation_start = audit_start - 31
    training = frame.loc[frame["step"] < validation_start].copy()
    validation = frame.loc[(frame["step"] >= validation_start) & (frame["step"] < audit_start)].copy()
    audit = frame.loc[frame["step"] >= audit_start].copy()
    if training.empty or validation.empty or audit.empty:
        raise ValueError("TEMPORAL_SPAN_INSUFFICIENT")
    for name, part in (("training", training), ("validation", validation), ("audit", audit)):
        if set(part["fraud"].unique()) != {0, 1}:
            raise ValueError(f"PARTITION_SINGLE_CLASS:{name}")
    return BankSimSplit(
        training,
        validation,
        audit,
        (min_step, validation_start - 1),
        (validation_start, audit_start - 1),
        (audit_start, max_step),
    )


def fit_amount_cutpoints(training: pd.DataFrame) -> tuple[float, ...]:
    legitimate = training.loc[training["fraud"].eq(0), "amount"]
    candidates = np.unique(legitimate.quantile([.2, .4, .6, .8]).to_numpy(float))
    low, high = float(legitimate.min()), float(legitimate.max())
    return tuple(float(value) for value in candidates[(candidates > low) & (candidates < high)])


def build_day_context(
    legitimate_audit: pd.DataFrame,
    *,
    amount_cutpoints: tuple[float, ...],
    minimum_stratum_size: int = 20,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Resolve the frozen day-only residual hierarchy without pseudo-time."""
    context = pd.DataFrame(index=legitimate_audit.index)
    context["calendar_day"] = legitimate_audit["step"].astype("int64").astype("string")
    context["amount_bin"] = np.searchsorted(
        np.asarray(amount_cutpoints, dtype=float), legitimate_audit["amount"].to_numpy(), side="right"
    )
    context["coarse_context"] = legitimate_audit["category"].astype("string").fillna("__MISSING__")
    hierarchy = (
        ("calendar_day", "amount_bin", "coarse_context"),
        ("calendar_day", "amount_bin"),
        ("calendar_day",),
    )
    resolved = pd.DataFrame(index=context.index)
    resolved["final_stratum_id"] = pd.NA
    resolved["fallback_level"] = pd.NA
    resolved["final_stratum_size"] = pd.NA
    unresolved = pd.Series(True, index=context.index)
    diagnostics: list[dict[str, Any]] = []
    for level, columns in enumerate(hierarchy, start=1):
        subset = context.loc[unresolved, list(columns)]
        keys = subset.astype(str).agg("|".join, axis=1)
        sizes = keys.groupby(keys, sort=True).transform("size")
        accepted = pd.Series(True, index=keys.index) if level == len(hierarchy) else sizes >= minimum_stratum_size
        positions = keys.index[accepted]
        resolved.loc[positions, "final_stratum_id"] = [
            f"L{level}:{','.join(columns)}::{key}" for key in keys.loc[positions]
        ]
        resolved.loc[positions, "fallback_level"] = level
        resolved.loc[positions, "final_stratum_size"] = sizes.loc[positions]
        diagnostics.append({
            "level": level,
            "columns": list(columns),
            "rows_entering": int(len(keys)),
            "rows_accepted": int(len(positions)),
            "accepted_strata": int(keys.loc[positions].nunique()),
        })
        unresolved.loc[positions] = False
    if unresolved.any() or resolved["final_stratum_id"].isna().any():
        raise ValueError("CONTEXT_UNRESOLVED")
    resolved["fallback_level"] = resolved["fallback_level"].astype("int64")
    resolved["final_stratum_size"] = resolved["final_stratum_size"].astype("int64")
    return context.join(resolved), diagnostics


def exact_budget_select(
    legitimate_audit: pd.DataFrame,
    scores: np.ndarray,
) -> tuple[np.ndarray, int, float, int]:
    if len(legitimate_audit) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("PREDICTION_NONFINITE")
    k = (len(legitimate_audit) + 25) // 50
    ranking = pd.DataFrame(
        {
            "score": np.asarray(scores, dtype=float),
            "source_event_id": legitimate_audit["source_event_id"].to_numpy(),
        }
    ).sort_values(["score", "source_event_id"], ascending=[False, True], kind="mergesort")
    selected = ranking.iloc[:k]
    ids = selected["source_event_id"].to_numpy(dtype=np.int64)
    threshold = float(selected["score"].min()) if k else float("nan")
    ties = int((ranking["score"] == threshold).sum()) if k else 0
    if len(ids) != k or len(set(ids.tolist())) != k:
        raise ValueError("EXACT_BUDGET_FAILURE")
    return ids, k, threshold, ties


def population_summary(
    legitimate_audit: pd.DataFrame,
    selected_ids: np.ndarray,
    *,
    exposure_min: int,
    exposure_max: int | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    working = legitimate_audit[["customer", "source_event_id"]].copy()
    working["false_positive"] = working["source_event_id"].isin(set(selected_ids.tolist())).astype("int8")
    entity = working.groupby("customer", sort=True)["false_positive"].agg(
        legitimate_exposure="size", false_positive_count="sum"
    )
    upper = True if exposure_max is None else entity["legitimate_exposure"] <= exposure_max
    entity["eligible"] = (entity["legitimate_exposure"] >= exposure_min) & upper
    entity["repeat_fp"] = entity["false_positive_count"] >= 2
    eligible = entity.loc[entity["eligible"]]
    denominator = int(len(eligible))
    numerator = int(eligible["repeat_fp"].sum())
    summary = {
        "exposure_min": exposure_min,
        "exposure_max": exposure_max,
        "eligible_entity_count": denominator,
        "repeated_fp_entity_count": numerator,
        "observed_repeat_fp_proportion": numerator / denominator if denominator else None,
        "status": "ESTIMABLE" if denominator else "NOT_ESTIMABLE",
        "reason": None if denominator else "ZERO_ELIGIBLE_ENTITIES",
    }
    return summary, entity.reset_index()


def permutation_reference(
    legitimate_audit: pd.DataFrame,
    context: pd.DataFrame,
    selected_ids: np.ndarray,
    *,
    population_bounds: tuple[tuple[int, int | None], ...],
    replicates: int,
    rng_seed: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    """Integer-index equivalent of the frozen fixed-count permutation reference."""
    if not legitimate_audit.index.equals(context.index):
        raise ValueError("CONTEXT_ALIGNMENT_FAILURE")
    working = pd.DataFrame({
        "customer": legitimate_audit["customer"].to_numpy(),
        "source_event_id": legitimate_audit["source_event_id"].to_numpy(),
        "final_stratum_id": context["final_stratum_id"].to_numpy(),
    }).reset_index(drop=True)
    working["false_positive"] = working["source_event_id"].isin(set(selected_ids.tolist())).astype("int8")
    entity_codes, entity_ids = pd.factorize(working["customer"], sort=True)
    exposure = np.bincount(entity_codes, minlength=len(entity_ids))
    groups = [np.asarray(index, dtype=np.int64) for index in working.groupby("final_stratum_id", sort=True).indices.values()]
    original = working["false_positive"].to_numpy(dtype=np.int8)
    original_group_counts = np.asarray([int(original[group].sum()) for group in groups], dtype=np.int64)
    eligible_masks: dict[str, np.ndarray] = {}
    for lower, upper in population_bounds:
        name = f"exposure_{lower}_{'plus' if upper is None else upper}"
        eligible_masks[name] = (exposure >= lower) & (True if upper is None else exposure <= upper)
    draws = {name: np.empty(replicates, dtype=np.float64) for name in eligible_masks}
    rng = np.random.default_rng(rng_seed)
    invariant_failures = 0
    for replicate in range(replicates):
        reassigned = original.copy()
        for group in groups:
            reassigned[group] = rng.permutation(original[group])
        if int(reassigned.sum()) != int(original.sum()):
            invariant_failures += 1
        if not np.array_equal(
            np.asarray([int(reassigned[group].sum()) for group in groups], dtype=np.int64),
            original_group_counts,
        ):
            invariant_failures += 1
        fp_counts = np.bincount(entity_codes, weights=reassigned, minlength=len(entity_ids))
        repeated = fp_counts >= 2
        for name, mask in eligible_masks.items():
            denominator = int(mask.sum())
            draws[name][replicate] = float(repeated[mask].sum() / denominator) if denominator else np.nan
    if invariant_failures:
        raise ValueError("REFERENCE_INVARIANT_FAILURE")
    summaries: dict[str, dict[str, Any]] = {}
    for name, values in draws.items():
        if np.isnan(values).all():
            summaries[name] = {
                "status": "NOT_ESTIMABLE",
                "reason": "ZERO_ELIGIBLE_ENTITIES",
                "reference_expectation": None,
                "reference_interval_95": None,
            }
        else:
            if not np.isfinite(values).all():
                raise ValueError("REFERENCE_NONFINITE")
            summaries[name] = {
                "status": "ESTIMABLE",
                "reason": None,
                "reference_expectation": float(values.mean()),
                "reference_interval_95": [float(x) for x in np.quantile(values, [.025, .975])],
            }
    diagnostics = {
        "replicates": replicates,
        "rng_seed": rng_seed,
        "stratum_count": len(groups),
        "total_false_positive_count": int(original.sum()),
        "stratum_false_positive_counts": original_group_counts.tolist(),
        "stratum_sizes": [int(len(group)) for group in groups],
        "invariant_failures": invariant_failures,
    }
    return summaries, draws, diagnostics
