#!/usr/bin/env python3
"""Read-only BankSim scientific preflight; no model fitting or score calculation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


REQUIRED = [
    "step", "customer", "age", "gender", "zipcodeOri", "merchant",
    "zipMerchant", "category", "amount", "fraud",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exposure_bucket(value: int) -> str:
    if value == 0:
        return "0"
    if value == 1:
        return "1"
    if value <= 4:
        return "2-4"
    if value <= 19:
        return "5-19"
    return "20+"


def amount_summary(values: pd.Series) -> dict[str, float | int]:
    quantiles = values.quantile([0, .25, .5, .75, .95, .99, 1])
    return {
        "n": int(values.size),
        "min": float(quantiles.loc[0]),
        "q25": float(quantiles.loc[.25]),
        "median": float(quantiles.loc[.5]),
        "q75": float(quantiles.loc[.75]),
        "q95": float(quantiles.loc[.95]),
        "q99": float(quantiles.loc[.99]),
        "max": float(quantiles.loc[1]),
        "mean": float(values.mean()),
    }


def label_counts(frame: pd.DataFrame) -> dict[str, int | float]:
    counts = frame["fraud"].value_counts().reindex([0, 1], fill_value=0)
    return {
        "rows": int(len(frame)),
        "legitimate": int(counts.loc[0]),
        "fraud": int(counts.loc[1]),
        "fraud_prevalence": float(counts.loc[1] / len(frame)) if len(frame) else float("nan"),
    }


def resolve_context(audit_legit: pd.DataFrame, cutpoints: np.ndarray) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    context = pd.DataFrame(index=audit_legit.index)
    context["calendar_day"] = audit_legit["step"].astype("int64").astype("string")
    context["amount_bin"] = np.searchsorted(cutpoints, audit_legit["amount"].to_numpy(), side="right")
    context["coarse_context"] = audit_legit["category"].astype("string").fillna("__MISSING__")

    hierarchy = [
        ("calendar_day", "amount_bin", "coarse_context"),
        ("calendar_day", "amount_bin"),
        ("calendar_day",),
    ]
    unresolved = pd.Series(True, index=context.index)
    context["final_stratum_id"] = pd.NA
    context["fallback_level"] = pd.NA
    context["final_stratum_size"] = pd.NA
    diagnostics: list[dict[str, object]] = []
    for level, columns in enumerate(hierarchy, start=1):
        subset = context.loc[unresolved, list(columns)]
        keys = subset.astype(str).agg("|".join, axis=1)
        counts = keys.groupby(keys).transform("size")
        final = level == len(hierarchy)
        accepted = pd.Series(True, index=keys.index) if final else counts >= 20
        accepted_idx = keys.index[accepted]
        accepted_sizes = counts.loc[accepted_idx]
        diagnostics.append({
            "level": level,
            "columns": list(columns),
            "rows_entering": int(len(keys)),
            "candidate_strata": int(keys.nunique()),
            "candidate_strata_ge_20": int(counts.loc[counts >= 20].groupby(keys.loc[counts >= 20]).first().size),
            "rows_accepted": int(len(accepted_idx)),
            "accepted_strata": int(keys.loc[accepted_idx].nunique()),
            "accepted_min_size": int(accepted_sizes.min()) if len(accepted_sizes) else None,
            "accepted_max_size": int(accepted_sizes.max()) if len(accepted_sizes) else None,
        })
        context.loc[accepted_idx, "final_stratum_id"] = [
            f"L{level}:{','.join(columns)}::{key}" for key in keys.loc[accepted_idx]
        ]
        context.loc[accepted_idx, "fallback_level"] = level
        context.loc[accepted_idx, "final_stratum_size"] = accepted_sizes
        unresolved.loc[accepted_idx] = False
    if unresolved.any() or context["final_stratum_id"].isna().any():
        raise RuntimeError("CONTEXT_UNRESOLVED")
    context["fallback_level"] = context["fallback_level"].astype(int)
    context["final_stratum_size"] = context["final_stratum_size"].astype(int)
    return context, diagnostics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    if list(frame.columns) != REQUIRED:
        raise RuntimeError(f"SCHEMA_MISMATCH: {list(frame.columns)!r}")
    frame.insert(0, "source_event_id", np.arange(len(frame), dtype=np.int64))

    for field in ["step", "amount", "fraud"]:
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    if frame[REQUIRED].isna().any().any():
        raise RuntimeError("CORE_FIELD_MISSING")
    if not np.equal(frame["step"], frame["step"].astype("int64")).all():
        raise RuntimeError("step must be integer-like")
    if set(frame["fraud"].unique()) != {0, 1}:
        raise RuntimeError(f"LABEL_INVALID: {sorted(frame['fraud'].unique())}")
    if frame["source_event_id"].duplicated().any():
        raise RuntimeError("EVENT_ID_INVALID")

    min_step = int(frame["step"].min())
    max_step = int(frame["step"].max())
    audit_start = max_step - 30
    validation_start = audit_start - 31
    masks = {
        "training": frame["step"] < validation_start,
        "validation": (frame["step"] >= validation_start) & (frame["step"] < audit_start),
        "audit": frame["step"] >= audit_start,
    }
    partitions = {name: frame.loc[mask].copy() for name, mask in masks.items()}
    if any(part.empty for part in partitions.values()):
        raise RuntimeError("TEMPORAL_SPAN_INSUFFICIENT")

    audit = partitions["audit"]
    audit_legit = audit.loc[audit["fraud"] == 0].copy()
    training_legit = partitions["training"].loc[partitions["training"]["fraud"] == 0]
    raw_cutpoints = training_legit["amount"].quantile([.2, .4, .6, .8]).to_numpy(float)
    cutpoints = np.unique(raw_cutpoints)
    low, high = float(training_legit["amount"].min()), float(training_legit["amount"].max())
    cutpoints = cutpoints[(cutpoints > low) & (cutpoints < high)]
    context, context_levels = resolve_context(audit_legit, cutpoints)

    all_audit_entities = pd.Index(audit["customer"].unique())
    legit_exposure = audit_legit.groupby("customer", sort=False).size().reindex(all_audit_entities, fill_value=0)
    exposure_hist = {key: 0 for key in ["0", "1", "2-4", "5-19", "20+"]}
    for value in legit_exposure:
        exposure_hist[exposure_bucket(int(value))] += 1
    primary_entities = legit_exposure[(legit_exposure >= 5) & (legit_exposure <= 19)]

    stable_profile = {}
    for column in ["age", "gender", "zipcodeOri"]:
        varying = frame.groupby("customer", sort=False)[column].nunique(dropna=False)
        stable_profile[column] = {
            "customers_with_multiple_values": int((varying > 1).sum()),
            "max_values_per_customer": int(varying.max()),
        }

    exact_duplicate_rows = int(frame[REQUIRED].duplicated(keep=False).sum())
    exact_duplicate_groups = int(frame.loc[frame[REQUIRED].duplicated(keep=False), REQUIRED].drop_duplicates().shape[0])
    final_sizes = context.groupby("final_stratum_id", sort=False).size()
    fallback_counts = context["fallback_level"].value_counts().sort_index()

    result = {
        "script": str(Path(__file__).resolve()),
        "python": sys.version,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "source": {
            "path": str(args.csv.resolve()),
            "sha256": sha256(args.csv),
            "bytes": args.csv.stat().st_size,
        },
        "schema": {
            "columns": REQUIRED,
            "dtypes_after_strict_numeric_parse": {name: str(dtype) for name, dtype in frame[REQUIRED].dtypes.items()},
            "missing_by_column": {name: int(value) for name, value in frame[REQUIRED].isna().sum().items()},
            "row_count": int(len(frame)),
            "source_event_id_unique": bool(frame["source_event_id"].is_unique),
            "exact_duplicate_rows_including_all_source_fields": exact_duplicate_rows,
            "exact_duplicate_groups": exact_duplicate_groups,
        },
        "chronology": {
            "step_min": min_step,
            "step_max": max_step,
            "distinct_steps": int(frame["step"].nunique()),
            "missing_steps": sorted(set(range(min_step, max_step + 1)) - set(frame["step"].astype(int).unique())),
            "timestamp_granularity": "integer day step only; no time-of-day or civil-date anchor",
            "training_steps": [min_step, validation_start - 1],
            "validation_steps": [validation_start, audit_start - 1],
            "audit_steps": [audit_start, max_step],
        },
        "labels": {name: label_counts(part) for name, part in {"overall": frame, **partitions}.items()},
        "entity": {
            "field": "customer",
            "missing": int(frame["customer"].isna().sum()),
            "unique_overall": int(frame["customer"].nunique()),
            "unique_audit": int(len(all_audit_entities)),
            "rows_per_customer_overall": {
                "min": int(frame.groupby("customer").size().min()),
                "median": float(frame.groupby("customer").size().median()),
                "max": int(frame.groupby("customer").size().max()),
            },
            "stable_profile_checks": stable_profile,
        },
        "audit_legitimate_exposure": {
            "all_audit_entities": int(len(all_audit_entities)),
            "audit_legitimate_transactions": int(len(audit_legit)),
            "bucket_entity_counts": exposure_hist,
            "primary_eligible_entities_5_19": int(len(primary_entities)),
            "primary_eligible_legitimate_transactions": int(primary_entities.sum()),
            "quantiles_all_audit_entities": {
                "min": int(legit_exposure.min()),
                "q25": float(legit_exposure.quantile(.25)),
                "median": float(legit_exposure.quantile(.5)),
                "q75": float(legit_exposure.quantile(.75)),
                "max": int(legit_exposure.max()),
            },
        },
        "operating_point": {
            "global_audit_legitimate_n": int(len(audit_legit)),
            "k_formula": "(N_legitimate + 25) // 50",
            "k": int((len(audit_legit) + 25) // 50),
            "not_computed_within_eligible_entities": True,
        },
        "amount": {name: amount_summary(part["amount"]) for name, part in {"overall": frame, **partitions}.items()},
        "context": {
            "candidate_fields": ["step as calendar_day label", "training-legitimate amount_bin", "category as coarse_context"],
            "missing": {
                "step": int(audit_legit["step"].isna().sum()),
                "amount": int(audit_legit["amount"].isna().sum()),
                "category": int(audit_legit["category"].isna().sum()),
            },
            "distinct_audit_values": {
                "calendar_day": int(audit_legit["step"].nunique()),
                "amount_bin": int(context["amount_bin"].nunique()),
                "coarse_context": int(context["coarse_context"].nunique()),
            },
            "training_legitimate_amount_cutpoints": [float(value) for value in cutpoints],
            "minimum_nonfinal_support": 20,
            "residual_fallback_diagnostics": context_levels,
            "final_strata": {
                "count": int(final_sizes.size),
                "min_size": int(final_sizes.min()),
                "median_size": float(final_sizes.median()),
                "max_size": int(final_sizes.max()),
                "singleton_count": int((final_sizes == 1).sum()),
                "rows_by_fallback_level": {str(int(key)): int(value) for key, value in fallback_counts.items()},
            },
            "all_legitimate_audit_rows_resolved": bool(context["final_stratum_id"].notna().all()),
        },
        "preflight_gate": {
            "record_count_matches_prior": bool(len(frame) == 594_643),
            "step_range_matches_prior": bool((min_step, max_step) == (0, 179)),
            "primary_entity_count_matches_prior": bool(len(primary_entities) == 150),
            "primary_legitimate_transaction_count_matches_prior": bool(primary_entities.sum() == 1_636),
            "both_classes_each_partition": all(set(part["fraud"].unique()) == {0, 1} for part in partitions.values()),
            "primary_nonempty": bool(len(primary_entities) > 0),
            "context_resolved": bool(context["final_stratum_id"].notna().all()),
        },
    }
    result["preflight_gate"]["decision"] = (
        "PASS_FOR_POSTCONFIRMATORY_DAY_LEVEL_ADAPTED_RUN"
        if all(value is True for key, value in result["preflight_gate"].items() if key != "decision")
        else "FAIL"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
