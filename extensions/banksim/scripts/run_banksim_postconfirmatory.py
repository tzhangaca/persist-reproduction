#!/usr/bin/env python3
"""Run the frozen post-confirmatory BankSim day-level validation exactly once."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

from adapters.banksim_day.adapter import (
    CATEGORICAL_FEATURES,
    FEATURE_EXCLUSIONS,
    NUMERIC_FEATURES,
    build_day_context,
    exact_budget_select,
    fit_amount_cutpoints,
    load_banksim,
    make_step_split,
    permutation_reference,
    population_summary,
)
from fp_persistence.model_registry import (
    V4_MODEL_SEEDS,
    V4_RQ1_FAMILIES,
    build_rq1_model_registry,
    fit_binary_model,
    summarize_family_persistence,
)


EXPECTED_CSV_SHA256 = "e37006f76d993bfaec3a02d717b4f0bdc1ebfa5d36449e91fb7c07e225278377"
EXPECTED_PLAN_SHA256 = "9f796c2e4e5ee389fa4ce5b8b70012f68c25302d419963fdaa17e8741734ef56"
PERMUTATION_REPLICATES = 2000
PERMUTATION_SEED = 2026091601
POPULATIONS = ((5, 19), (2, 4), (20, None))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_score_hash(event_ids: np.ndarray, scores: np.ndarray) -> str:
    order = np.argsort(event_ids, kind="mergesort")
    ids = np.asarray(event_ids[order], dtype="<i8")
    values = np.asarray(scores[order], dtype="<f8")
    digest = hashlib.sha256()
    digest.update(b"banksim-audit-score-vector-v1\0")
    digest.update(ids.tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def canonical_id_hash(ids: np.ndarray) -> str:
    ordered = np.sort(np.asarray(ids, dtype="<i8"), kind="mergesort")
    digest = hashlib.sha256()
    digest.update(b"banksim-selected-event-ids-v1\0")
    digest.update(ordered.tobytes())
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            return None
        return number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n")


def combine_population(
    observed: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    if observed["status"] != "ESTIMABLE" or reference["status"] != "ESTIMABLE":
        return {
            **observed,
            "reference_expectation": None,
            "reference_interval_95": None,
            "excess_repeat_fp_percentage_points": None,
            "observed_expected_ratio": {"state": "NOT_ESTIMABLE", "value": None},
            "excess_repeated_fp_entity_count": None,
        }
    observed_p = float(observed["observed_repeat_fp_proportion"])
    expected = float(reference["reference_expectation"])
    if expected > 0:
        ratio = {"state": "FINITE", "value": observed_p / expected}
    elif observed_p > 0:
        ratio = {"state": "POSITIVE_INFINITY", "value": None}
    else:
        ratio = {"state": "UNDEFINED_ZERO_OVER_ZERO", "value": None}
    denominator = int(observed["eligible_entity_count"])
    return {
        **observed,
        "reference_expectation": expected,
        "reference_interval_95": reference["reference_interval_95"],
        "excess_repeat_fp_percentage_points": (observed_p - expected) * 100,
        "observed_expected_ratio": ratio,
        "excess_repeated_fp_entity_count": observed["repeated_fp_entity_count"] - expected * denominator,
    }


def runtime_metadata() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": joblib.__version__,
        "cpu_count": os.cpu_count(),
    }


def artifact_hashes(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "artifact_hashes.json"
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise RuntimeError("Output directory must not already exist")
    if sha256(args.csv) != EXPECTED_CSV_SHA256:
        raise RuntimeError("HASH_MISMATCH: BankSim CSV")
    if sha256(args.plan) != EXPECTED_PLAN_SHA256:
        raise RuntimeError("HASH_MISMATCH: frozen analysis plan")

    args.output_dir.mkdir(parents=True)
    (args.output_dir / "runs").mkdir()
    start_all = time.time()
    write_json(args.output_dir / "runtime_metadata.json", runtime_metadata())
    write_json(args.output_dir / "source_provenance.json", {
        "dataset": "BankSim",
        "source_csv": str(args.csv.resolve()),
        "source_csv_sha256": EXPECTED_CSV_SHA256,
        "analysis_plan": str(args.plan.resolve()),
        "analysis_plan_sha256": EXPECTED_PLAN_SHA256,
        "scientific_baseline_commit": "775286696ce0523555a9c996d5f51843df78ff07",
        "label": "post-confirmatory, day-level adapted external synthetic validation",
    })

    frame = load_banksim(args.csv)
    split = make_step_split(frame)
    audit_legit = split.audit.loc[split.audit["fraud"].eq(0)].copy()
    cutpoints = fit_amount_cutpoints(split.training)
    context, context_diagnostics = build_day_context(
        audit_legit, amount_cutpoints=cutpoints, minimum_stratum_size=20
    )
    context_export = audit_legit[["source_event_id", "customer", "step", "amount", "category"]].copy()
    context_export = context_export.join(context[["calendar_day", "amount_bin", "coarse_context", "final_stratum_id", "fallback_level", "final_stratum_size"]])
    context_export.to_csv(args.output_dir / "audit_legitimate_context_assignments.csv.gz", index=False, compression="gzip")
    write_json(args.output_dir / "design_snapshot.json", {
        "record_count": len(frame),
        "partition_steps": {
            "training": split.training_steps,
            "validation": split.validation_steps,
            "audit": split.audit_steps,
        },
        "partition_counts": {
            name: {
                "rows": len(part),
                "legitimate": int(part["fraud"].eq(0).sum()),
                "fraud": int(part["fraud"].eq(1).sum()),
            }
            for name, part in (("training", split.training), ("validation", split.validation), ("audit", split.audit))
        },
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_exclusions": FEATURE_EXCLUSIONS,
        "amount_cutpoints": cutpoints,
        "context_hierarchy": [
            ["calendar_day", "amount_bin", "coarse_context"],
            ["calendar_day", "amount_bin"],
            ["calendar_day"],
        ],
        "context_diagnostics": context_diagnostics,
        "global_audit_legitimate_count": len(audit_legit),
        "global_exact_budget_k": (len(audit_legit) + 25) // 50,
        "populations": POPULATIONS,
        "permutation_replicates": PERMUTATION_REPLICATES,
        "permutation_seed": PERMUTATION_SEED,
    })

    aggregate: list[dict[str, Any]] = []
    for spec in build_rq1_model_registry():
        run_name = f"{spec.family}__seed_{spec.seed}"
        run_dir = args.output_dir / "runs" / run_name
        run_dir.mkdir()
        print(f"START {run_name}", flush=True)
        run_start = time.time()
        try:
            fitted = fit_binary_model(
                spec,
                split.training,
                split.training["fraud"],
                split.validation,
                split.validation["fraud"],
                numeric_features=NUMERIC_FEATURES,
                categorical_features=CATEGORICAL_FEATURES,
            )
            fit_seconds = time.time() - run_start
            predict_start = time.time()
            audit_scores = fitted.predict_scores(split.audit)
            validation_scores = fitted.predict_scores(split.validation)
            predict_seconds = time.time() - predict_start
            if not np.isfinite(audit_scores).all() or not np.isfinite(validation_scores).all():
                raise RuntimeError("PREDICTION_NONFINITE")

            model_path = run_dir / "model_and_preprocessor.joblib"
            joblib.dump(fitted, model_path, compress=3)
            legitimate_mask = split.audit["fraud"].eq(0).to_numpy()
            legitimate_scores = audit_scores[legitimate_mask]
            selected_ids, k, threshold, ties = exact_budget_select(audit_legit, legitimate_scores)
            if not set(selected_ids.tolist()).issubset(set(audit_legit["source_event_id"].tolist())):
                raise RuntimeError("EXACT_BUDGET_FAILURE")

            score_export = split.audit[["source_event_id", "step", "customer", "fraud"]].copy()
            score_export["score"] = audit_scores
            score_export["selected_false_positive"] = (
                score_export["source_event_id"].isin(set(selected_ids.tolist())) & score_export["fraud"].eq(0)
            ).astype("int8")
            score_path = run_dir / "audit_score_vector.csv.gz"
            score_export.to_csv(score_path, index=False, compression="gzip", float_format="%.17g")
            selected_path = run_dir / "selected_event_ids.txt"
            selected_path.write_text("\n".join(map(str, np.sort(selected_ids))) + "\n")

            observed: dict[str, dict[str, Any]] = {}
            entity_frames: dict[str, pd.DataFrame] = {}
            for lower, upper in POPULATIONS:
                key = f"exposure_{lower}_{'plus' if upper is None else upper}"
                observed[key], entity_frames[key] = population_summary(
                    audit_legit, selected_ids, exposure_min=lower, exposure_max=upper
                )
                entity_frames[key].to_csv(run_dir / f"entities_{key}.csv", index=False)

            reference_start = time.time()
            reference, draws, reference_diagnostics = permutation_reference(
                audit_legit,
                context,
                selected_ids,
                population_bounds=POPULATIONS,
                replicates=PERMUTATION_REPLICATES,
                rng_seed=PERMUTATION_SEED,
            )
            reference_seconds = time.time() - reference_start
            np.savez_compressed(run_dir / "permutation_draws.npz", **draws)
            write_json(run_dir / "permutation_diagnostics.json", reference_diagnostics)

            populations = {
                key: combine_population(observed[key], reference[key])
                for key in observed
            }
            labels = split.audit["fraud"].to_numpy(dtype=int)
            fraud_scores = audit_scores[labels == 1]
            legit_series = pd.Series(legitimate_scores)
            quantiles = legit_series.quantile([.975, .98, .985])
            full_percentile = float((audit_scores <= threshold).mean())
            fraud_percentile = float((fraud_scores <= threshold).mean())
            selected_hash = canonical_id_hash(selected_ids)
            score_hash = canonical_score_hash(
                split.audit["source_event_id"].to_numpy(dtype=np.int64), audit_scores
            )
            primary_entities = entity_frames["exposure_5_19"]
            repeated_primary_ids = primary_entities.loc[
                primary_entities["eligible"] & primary_entities["repeat_fp"], "customer"
            ].astype(str).tolist()
            result = {
                "status": "COMPLETE",
                "family": spec.family,
                "configuration": spec.configuration,
                "seed": spec.seed,
                "parameters": dict(spec.parameters),
                "active_numeric_features": list(fitted.preprocessor.numeric_features),
                "active_categorical_features": list(fitted.preprocessor.categorical_features),
                "metrics": {
                    "pr_auc": float(average_precision_score(labels, audit_scores)),
                    "roc_auc": float(roc_auc_score(labels, audit_scores)),
                },
                "exact_budget": {
                    "global_audit_legitimate_n": len(audit_legit),
                    "k": k,
                    "fraction": 0.02,
                    "tie_break": "score descending, source_event_id ascending",
                    "threshold_score": threshold,
                    "legitimate_tied_at_threshold": ties,
                    "selected_event_ids_sha256": selected_hash,
                },
                "audit_score_vector_sha256": score_hash,
                "score_tail_diagnostics": {
                    "threshold_percentile_full_audit": full_percentile,
                    "threshold_percentile_fraud_scores": fraud_percentile,
                    "legitimate_score_q97_5": float(quantiles.loc[.975]),
                    "legitimate_score_q98_0": float(quantiles.loc[.98]),
                    "legitimate_score_q98_5": float(quantiles.loc[.985]),
                    "legitimate_q98_5_minus_q97_5": float(quantiles.loc[.985] - quantiles.loc[.975]),
                },
                "populations": populations,
                "primary_repeated_fp_entity_ids": repeated_primary_ids,
                "runtime_seconds": {
                    "fit": fit_seconds,
                    "predict": predict_seconds,
                    "reference": reference_seconds,
                    "total": time.time() - run_start,
                },
                "model_artifact": {
                    "path": model_path.name,
                    "sha256": sha256(model_path),
                },
            }
            write_json(run_dir / "results.json", result)
            write_json(run_dir / "artifact_hashes.json", artifact_hashes(run_dir))
            primary = populations["exposure_5_19"]
            aggregate.append({
                "family": spec.family,
                "seed": spec.seed,
                "status": "COMPLETE",
                "failure_code": "",
                "eligible_entity_count": primary["eligible_entity_count"],
                "repeated_fp_entity_count": primary["repeated_fp_entity_count"],
                "observed_repeat_fp_proportion": primary["observed_repeat_fp_proportion"],
                "reference_expectation": primary["reference_expectation"],
                "reference_interval_95_low": primary["reference_interval_95"][0],
                "reference_interval_95_high": primary["reference_interval_95"][1],
                "excess_repeat_fp_percentage_points": primary["excess_repeat_fp_percentage_points"],
                "observed_expected_ratio_state": primary["observed_expected_ratio"]["state"],
                "observed_expected_ratio_value": primary["observed_expected_ratio"]["value"],
                "excess_repeated_fp_entity_count": primary["excess_repeated_fp_entity_count"],
                "pr_auc": result["metrics"]["pr_auc"],
                "roc_auc": result["metrics"]["roc_auc"],
                "k": k,
                "selected_event_ids_sha256": selected_hash,
                "audit_score_vector_sha256": score_hash,
                "run_directory": str(run_dir),
            })
            print(
                f"COMPLETE {run_name} total_seconds={time.time() - run_start:.3f}",
                flush=True,
            )
        except Exception as error:
            failure = {
                "status": "FAILED",
                "family": spec.family,
                "configuration": spec.configuration,
                "seed": spec.seed,
                "failure_code": str(error).split(":", 1)[0],
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "runtime_seconds": time.time() - run_start,
            }
            write_json(run_dir / "execution_error.json", failure)
            aggregate.append({
                "family": spec.family,
                "seed": spec.seed,
                "status": "FAILED",
                "failure_code": failure["failure_code"],
                "run_directory": str(run_dir),
            })
            print(f"FAILED {run_name}: {type(error).__name__}: {error}", flush=True)

    aggregate_frame = pd.DataFrame(aggregate)
    aggregate_frame.to_csv(args.output_dir / "banksim_model_seed_results.csv", index=False)
    family_summaries = []
    for family in V4_RQ1_FAMILIES:
        family_rows = aggregate_frame.loc[
            (aggregate_frame["family"] == family) & (aggregate_frame["status"] == "COMPLETE")
        ]
        if len(family_rows) == 4:
            estimates = {
                int(row.seed): float(row.excess_repeat_fp_percentage_points)
                for row in family_rows.itertuples()
            }
            family_summaries.append(asdict(summarize_family_persistence(family, estimates)))
        else:
            family_summaries.append({
                "family": family,
                "classification": "INCOMPLETE",
                "completed_seeds": family_rows["seed"].astype(int).tolist(),
            })
    write_json(args.output_dir / "family_summaries.json", {
        "family_summaries": family_summaries,
        "completed_runs": int((aggregate_frame["status"] == "COMPLETE").sum()),
        "failed_runs": int((aggregate_frame["status"] == "FAILED").sum()),
        "total_runtime_seconds": time.time() - start_all,
    })
    write_json(args.output_dir / "artifact_hashes.json", artifact_hashes(args.output_dir))
    print(
        f"ALL_ATTEMPTS_FINISHED completed={(aggregate_frame['status'] == 'COMPLETE').sum()} "
        f"failed={(aggregate_frame['status'] == 'FAILED').sum()}",
        flush=True,
    )
    return 0 if (aggregate_frame["status"] == "COMPLETE").all() else 2


if __name__ == "__main__":
    raise SystemExit(main())
