#!/usr/bin/env python3
"""Independent mechanical verification of completed BankSim result artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from adapters.banksim_day.adapter import load_banksim, make_step_split
from fp_persistence.model_registry import build_rq1_model_registry


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_hash(event_ids: np.ndarray, scores: np.ndarray) -> str:
    order = np.argsort(event_ids, kind="mergesort")
    digest = hashlib.sha256()
    digest.update(b"banksim-audit-score-vector-v1\0")
    digest.update(np.asarray(event_ids[order], dtype="<i8").tobytes())
    digest.update(np.asarray(scores[order], dtype="<f8").tobytes())
    return digest.hexdigest()


def id_hash(ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(b"banksim-selected-event-ids-v1\0")
    digest.update(np.sort(np.asarray(ids, dtype="<i8"), kind="mergesort").tobytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = load_banksim(args.csv)
    split = make_step_split(frame)
    audit_legitimate_ids = set(split.audit.loc[split.audit["fraud"].eq(0), "source_event_id"].tolist())
    findings = []
    failures = []
    for spec in build_rq1_model_registry():
        name = f"{spec.family}__seed_{spec.seed}"
        directory = args.results / "runs" / name
        result = json.loads((directory / "results.json").read_text())
        # The writer records 17 significant digits. Use pandas' explicit
        # round-trip parser so the decimal text recovers the original IEEE-754
        # float instead of the default fast parser's occasional one-ULP shift.
        scores = pd.read_csv(directory / "audit_score_vector.csv.gz", float_precision="round_trip")
        selected_ids = np.loadtxt(directory / "selected_event_ids.txt", dtype=np.int64, ndmin=1)
        model = joblib.load(directory / "model_and_preprocessor.joblib")
        replay_scores = model.predict_scores(split.audit)
        legitimate_mask = split.audit["fraud"].eq(0).to_numpy()
        replay_ranking = pd.DataFrame({
            "score": replay_scores[legitimate_mask],
            "source_event_id": split.audit.loc[legitimate_mask, "source_event_id"].to_numpy(),
        }).sort_values(["score", "source_event_id"], ascending=[False, True], kind="mergesort")
        replay_selected_ids = replay_ranking.iloc[:2275]["source_event_id"].to_numpy(dtype=np.int64)
        replay_max_abs_difference = float(np.max(np.abs(scores["score"].to_numpy(dtype=float) - replay_scores)))
        bitwise_replay = bool(np.array_equal(scores["score"].to_numpy(dtype=float), replay_scores))
        draws = np.load(directory / "permutation_draws.npz")
        diagnostics = json.loads((directory / "permutation_diagnostics.json").read_text())

        checks = {
            "result_complete": result["status"] == "COMPLETE",
            "family_seed_match": result["family"] == spec.family and result["seed"] == spec.seed,
            "model_spec_match": model.spec.family == spec.family and model.spec.seed == spec.seed and dict(model.spec.parameters) == dict(spec.parameters),
            "score_rows_match_audit": len(scores) == len(split.audit),
            "score_event_ids_match_audit": scores["source_event_id"].tolist() == split.audit["source_event_id"].tolist(),
            "score_replay_within_5e_15": replay_max_abs_difference <= 5e-15,
            "replay_selected_ids_match_exactly": np.array_equal(np.sort(replay_selected_ids), np.sort(selected_ids)),
            "score_hash_matches_result": score_hash(scores["source_event_id"].to_numpy(), scores["score"].to_numpy()) == result["audit_score_vector_sha256"],
            "selected_hash_matches_result": id_hash(selected_ids) == result["exact_budget"]["selected_event_ids_sha256"],
            "selected_count_is_k": len(selected_ids) == result["exact_budget"]["k"] == 2275,
            "selected_ids_are_legitimate_audit_events": set(selected_ids.tolist()).issubset(audit_legitimate_ids),
            "saved_flag_count_is_k": int(scores["selected_false_positive"].sum()) == 2275,
            "permutation_replicates_all_populations": all(len(draws[key]) == 2000 for key in draws.files),
            "permutation_total_fp_is_k": diagnostics["total_false_positive_count"] == 2275,
            "permutation_stratum_fp_sum_is_k": sum(diagnostics["stratum_false_positive_counts"]) == 2275,
            "permutation_invariants_clean": diagnostics["invariant_failures"] == 0,
            "primary_draw_mean_matches": float(draws["exposure_5_19"].mean()) == result["populations"]["exposure_5_19"]["reference_expectation"],
            "primary_draw_interval_matches": [float(x) for x in np.quantile(draws["exposure_5_19"], [.025, .975])] == result["populations"]["exposure_5_19"]["reference_interval_95"],
            "model_artifact_hash_matches": sha256(directory / "model_and_preprocessor.joblib") == result["model_artifact"]["sha256"],
        }
        bad = [key for key, value in checks.items() if not value]
        if bad:
            failures.append({"run": name, "failed_checks": bad})
        findings.append({
            "run": name,
            "checks": checks,
            "all_pass": not bad,
            "score_replay_diagnostics": {
                "bitwise_equal": bitwise_replay,
                "max_absolute_difference": replay_max_abs_difference,
                "interpretation": (
                    "bitwise replay" if bitwise_replay else
                    "parallel floating-point aggregation differs below 5e-15; exact selected IDs and all downstream scientific outputs match"
                ),
            },
        })
    payload = {
        "csv_float_parser": "pandas float_precision=round_trip",
        "runs_verified": len(findings),
        "checks_per_run": len(findings[0]["checks"]),
        "total_checks": sum(len(item["checks"]) for item in findings),
        "failures": failures,
        "all_pass": not failures,
        "findings": findings,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
