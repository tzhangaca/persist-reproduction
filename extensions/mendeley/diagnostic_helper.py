#!/usr/bin/env python3
"""Isolated RF seed-303 diagnostic runner for the Mendeley P0 audit.

This imports the frozen bundle's feature/context/flag helpers without editing
them, duplicates the frozen RF parameterization except for an explicit
diagnostic n_jobs argument, and saves forensic artifacts in a new directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import hypergeom
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_info


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_text_hash(lines) -> str:
    h = hashlib.sha256()
    for values in lines:
        for value in values:
            b = str(value).encode("utf-8")
            h.update(len(b).to_bytes(8, "big"))
            h.update(b)
        h.update(b"\n")
    return h.hexdigest()


def hash_array_rows(array: np.ndarray, indices: np.ndarray, chunk=32768) -> str:
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(str((len(indices), array.shape[1])).encode())
    for start in range(0, len(indices), chunk):
        x = np.ascontiguousarray(array[indices[start:start + chunk]])
        h.update(x.tobytes(order="C"))
    return h.hexdigest()


def model_structure_hash(model: RandomForestClassifier) -> str:
    h = hashlib.sha256()
    params = json.dumps(model.get_params(deep=False), sort_keys=True, default=str)
    h.update(params.encode())
    for est in model.estimators_:
        tree = est.tree_
        for arr in (
            tree.children_left,
            tree.children_right,
            tree.feature,
            tree.threshold,
            tree.value,
            tree.n_node_samples,
            tree.weighted_n_node_samples,
        ):
            x = np.ascontiguousarray(arr)
            h.update(str(x.dtype).encode())
            h.update(str(x.shape).encode())
            h.update(x.tobytes(order="C"))
    return h.hexdigest()


def diagnostic_reference(
    eligible_ids,
    entities,
    strata,
    flags,
    *,
    B,
    seed,
    population,
    out,
):
    elig_lookup = {x: i for i, x in enumerate(eligible_ids)}
    n = len(eligible_ids)
    obs_counts = (
        pd.Series(entities[flags.astype(bool)])
        .value_counts()
        .reindex(eligible_ids, fill_value=0)
        .to_numpy()
    )
    repeated = [str(eligible_ids[i]) for i in np.flatnonzero(obs_counts >= 2)]
    pd.DataFrame(
        {
            "entity_id": [str(x) for x in eligible_ids],
            "selected_fp_count": obs_counts.astype(int),
            "repeat_fp": (obs_counts >= 2).astype(int),
        }
    ).to_csv(out / f"entity_counts_{population}.csv", index=False)

    if n == 0:
        return {
            "status": "NOT_ESTIMABLE",
            "observed": None,
            "reference_mean": None,
            "analytic_reference_mean": None,
            "excess_pp": None,
            "reference_interval": None,
            "eligible_order_hash": canonical_text_hash([]),
            "eligible_sorted_hash": canonical_text_hash([]),
            "repeated_entity_ids": [],
        }

    eidx = np.array([elig_lookup.get(x, -1) for x in entities], dtype=np.int32)
    codes, labels = pd.factorize(strata, sort=True)
    sort_idx = np.argsort(codes, kind="stable")
    ordered_codes = codes[sort_idx]
    boundaries = np.r_[0, np.flatnonzero(np.diff(ordered_codes)) + 1, len(codes)]
    kgroup = np.bincount(codes, weights=flags, minlength=len(labels)).astype(int)
    p0 = np.ones(n, dtype=np.float64)
    p1 = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(seed)
    rng_initial = rng.bit_generator.state
    draws = np.zeros((B, n), dtype=np.uint16)
    strata_rows = []
    exchangeable_groups = 0
    for gi, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        M = int(b - a)
        K = int(kgroup[gi])
        these = eidx[sort_idx[a:b]]
        elig = these[these >= 0]
        idx, n_is = np.unique(elig, return_counts=True)
        strata_rows.append(
            {
                "final_stratum": str(labels[gi]),
                "events_M": M,
                "fixed_flags_K": K,
                "eligible_events": int(len(elig)),
                "eligible_entities": int(len(idx)),
            }
        )
        if K == 0 or len(elig) == 0:
            continue
        for i, ni in zip(idx, n_is):
            q0 = float(hypergeom.pmf(0, M, int(ni), K))
            q1 = float(hypergeom.pmf(1, M, int(ni), K))
            old0, old1 = p0[i], p1[i]
            p1[i] = old1 * q0 + old0 * q1
            p0[i] = old0 * q0
        cats = np.r_[n_is, M - len(elig)].astype(int)
        samples = rng.multivariate_hypergeometric(cats, K, size=B, method="marginals")
        draws[:, idx] += samples[:, :len(idx)].astype(np.uint16)
        exchangeable_groups += 1
    reps = np.mean(draws >= 2, axis=1)
    np.save(out / f"reference_replicates_{population}.npy", reps, allow_pickle=False)
    pd.DataFrame(strata_rows).to_csv(out / f"strata_diagnostics_{population}.csv", index=False)
    analytic = float(np.mean(1 - p0 - p1))
    mc = float(np.mean(reps))
    observed = float(np.mean(obs_counts >= 2))
    return {
        "status": "ESTIMABLE",
        "eligible_entities": int(n),
        "observed": observed,
        "repeated_entities": int((obs_counts >= 2).sum()),
        "repeated_entity_ids": sorted(repeated),
        "reference_mean": mc,
        "analytic_reference_mean": analytic,
        "analytic_minus_mc_pp": 100 * (analytic - mc),
        "excess_pp": 100 * (observed - mc),
        "reference_interval": [float(x) for x in np.quantile(reps, [.025, .975])],
        "replicates": int(B),
        "seed": int(seed),
        "replicate_vector_sha256": sha256_file(out / f"reference_replicates_{population}.npy"),
        "rng_initial_state": rng_initial,
        "rng_final_state": rng.bit_generator.state,
        "eligible_order_hash": canonical_text_hash((str(x),) for x in eligible_ids),
        "eligible_sorted_hash": canonical_text_hash((str(x),) for x in sorted(map(str, eligible_ids))),
        "fixed_stratum_budget_sum": int(kgroup.sum()),
        "final_strata": int(len(labels)),
        "exchangeable_groups": int(exchangeable_groups),
        "final_strata_with_flags_and_eligible_events": int(exchangeable_groups),
        "total_fp_flags": int(flags.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-root", type=pathlib.Path, required=True)
    ap.add_argument("--input", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--n-jobs", type=int, choices=[3, 4], required=True)
    ap.add_argument("--run-label", required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing existing output directory: {args.out}")
    args.out.mkdir(parents=True)

    sys.path.insert(0, str(args.research_root / "src"))
    runner_path = args.research_root / "run_mendeley_external.py"
    spec = importlib.util.spec_from_file_location("frozen_mendeley_runner", runner_path)
    frozen = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(frozen)

    protocol_path = args.research_root / "protocol" / "MENDELEY_POSTCONFIRMATORY_V1_FROZEN.json"
    protocol_hash = sha256_file(protocol_path)
    source_hash = sha256_file(args.input)
    protocol = json.loads(protocol_path.read_text())
    if protocol_hash != frozen.EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError("protocol hash mismatch")
    if source_hash != protocol["source_sha256"]:
        raise RuntimeError("source hash mismatch")

    start = time.time()
    df = pd.read_csv(
        args.input,
        low_memory=False,
        dtype={"transaction_id": "string", "customer_id": "string"},
    )
    ts = pd.to_datetime(df.timestamp, utc=True)
    dates = ts.dt.strftime("%Y-%m-%d")
    train = dates.between(*protocol["chronology"]["train"])
    valid = dates.between(*protocol["chronology"]["validation"])
    audit = dates.between(*protocol["chronology"]["audit"])
    if int((train | valid | audit).sum()) != len(df):
        raise RuntimeError("split leaves rows out")
    y = df.is_fraud.to_numpy(dtype=np.int8)
    legit_audit = df.loc[audit & (df.is_fraud == 0)].copy().reset_index(drop=True)
    aug, cuts = frozen.resolve_reference_config(
        legit_audit, df.loc[train & (df.is_fraud == 0), "amount"]
    )
    exp = aug.customer_id.value_counts()
    eligible = {
        "2-4": exp[(exp >= 2) & (exp <= 4)].index.tolist(),
        "5-19": exp[(exp >= 5) & (exp <= 19)].index.tolist(),
        "20+": exp[exp >= 20].index.tolist(),
    }
    X = frozen.get_matrices(df, train.to_numpy(), valid.to_numpy(), audit.to_numpy())
    t, v, a = train.to_numpy(), valid.to_numpy(), audit.to_numpy()
    split_indices = {"train": np.flatnonzero(t), "validation": np.flatnonzero(v), "audit": np.flatnonzero(a)}
    matrix_hashes = {name: hash_array_rows(X, idx) for name, idx in split_indices.items()}

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=args.n_jobs,
        random_state=303,
    )
    model.fit(X[t], y[t])
    validation_scores = model.predict_proba(X[v])[:, 1]
    audit_scores_all = model.predict_proba(X[a])[:, 1]
    audit_ids_all = df.loc[a, "transaction_id"].astype(str).to_numpy()
    audit_labels_all = y[a]
    all_order = np.argsort(audit_ids_all, kind="stable")
    pd.DataFrame(
        {
            "transaction_id": audit_ids_all[all_order],
            "is_fraud": audit_labels_all[all_order],
            "score": audit_scores_all[all_order],
            "score_hex": [float(x).hex() for x in audit_scores_all[all_order]],
        }
    ).to_csv(args.out / "audit_scores_all.csv", index=False)

    legit_scores = audit_scores_all[audit_labels_all == 0]
    flags = frozen.build_flags(aug, legit_scores)
    K = int(flags.sum())
    ids = aug.transaction_id.astype(str).to_numpy()
    rank_order = np.lexsort((ids, -legit_scores))
    selected_order = rank_order[:K]
    selected_ids = ids[selected_order]
    exposure_by_entity = exp.to_dict()
    assignment = pd.DataFrame(
        {
            "transaction_id": ids,
            "customer_id": aug.customer_id.astype(str).to_numpy(),
            "final_stratum": aug.final_stratum.astype(str).to_numpy(),
            "legitimate_exposure": [int(exposure_by_entity[x]) for x in aug.customer_id],
            "score": legit_scores,
            "score_hex": [float(x).hex() for x in legit_scores],
            "selected_flag": flags.astype(int),
        }
    ).sort_values("transaction_id", kind="stable")
    assignment.to_csv(args.out / "legitimate_audit_assignments.csv", index=False)
    pd.DataFrame(
        {
            "selection_rank": np.arange(1, K + 1),
            "transaction_id": selected_ids,
            "customer_id": aug.customer_id.to_numpy()[selected_order],
            "final_stratum": aug.final_stratum.to_numpy()[selected_order],
            "score": legit_scores[selected_order],
            "score_hex": [float(x).hex() for x in legit_scores[selected_order]],
        }
    ).to_csv(args.out / "selected_events.csv", index=False)

    canonical_order = np.argsort(ids, kind="stable")
    score_hash = canonical_text_hash(
        (ids[i], float(legit_scores[i]).hex()) for i in canonical_order
    )
    flag_hash = canonical_text_hash(
        (ids[i], int(flags[i])) for i in canonical_order
    )
    selected_hash = canonical_text_hash((x,) for x in sorted(selected_ids))
    strata_hash = canonical_text_hash(
        (ids[i], str(aug.final_stratum.iloc[i])) for i in canonical_order
    )
    cutoff = float(legit_scores[selected_order[-1]]) if K else None
    cutoff_equal_total = int(np.count_nonzero(legit_scores == cutoff)) if K else 0
    cutoff_equal_selected = int(np.count_nonzero(legit_scores[selected_order] == cutoff)) if K else 0

    reference = {}
    for pop, entity_ids in eligible.items():
        reference[pop] = diagnostic_reference(
            entity_ids,
            aug.customer_id.to_numpy(),
            aug.final_stratum.to_numpy(),
            flags,
            B=2000,
            seed=2026091601,
            population=pop.replace("+", "plus"),
            out=args.out,
        )
        frozen_summary = frozen.run_conditional_reference(
            entity_ids,
            aug.customer_id.to_numpy(),
            aug.final_stratum.to_numpy(),
            flags,
            B=2000,
            seed=2026091601,
        )
        shared = {k: reference[pop].get(k) for k in frozen_summary}
        if shared != frozen_summary:
            raise AssertionError(f"instrumented reference differs for {pop}: {shared} != {frozen_summary}")

    model_path = args.out / "rf_seed303.joblib"
    joblib.dump(model, model_path, compress=3)
    try:
        pip_freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True, stderr=subprocess.STDOUT
        ).splitlines()
    except Exception as exc:
        pip_freeze = [f"ERROR: {exc}"]

    audit_pr = float(average_precision_score(audit_labels_all, audit_scores_all))
    audit_roc = float(roc_auc_score(audit_labels_all, audit_scores_all))
    result = {
        "schema": "RF303_DIAGNOSTIC_V1",
        "run_label": args.run_label,
        "n_jobs": args.n_jobs,
        "seed": 303,
        "protocol_sha256": protocol_hash,
        "source_sha256": source_hash,
        "runner_sha256": sha256_file(runner_path),
        "chronology": {
            "train": protocol["chronology"]["train"],
            "validation": protocol["chronology"]["validation"],
            "audit": protocol["chronology"]["audit"],
            "counts": {name: int(len(idx)) for name, idx in split_indices.items()},
            "label_counts": {
                name: {"legitimate": int(np.sum(y[idx] == 0)), "fraud": int(np.sum(y[idx] == 1))}
                for name, idx in split_indices.items()
            },
        },
        "feature_matrix": {"shape": list(X.shape), "dtype": str(X.dtype), "split_hashes": matrix_hashes},
        "amount_cutpoints": cuts,
        "model_params": model.get_params(deep=False),
        "model_structure_sha256": model_structure_hash(model),
        "model_artifact_sha256": sha256_file(model_path),
        "metrics": {
            "validation_pr_auc": float(average_precision_score(y[v], validation_scores)),
            "validation_roc_auc": float(roc_auc_score(y[v], validation_scores)),
            "audit_pr_auc": audit_pr,
            "audit_roc_auc": audit_roc,
        },
        "selection": {
            "legitimate_audit": int(len(aug)),
            "n_select": K,
            "tie_order": "descending score, ascending transaction_id",
            "score_by_event_sha256": score_hash,
            "flag_by_event_sha256": flag_hash,
            "selected_event_ids_sha256": selected_hash,
            "strata_by_event_sha256": strata_hash,
            "cutoff_score": cutoff,
            "cutoff_score_hex": float(cutoff).hex() if cutoff is not None else None,
            "events_equal_to_cutoff": cutoff_equal_total,
            "selected_events_equal_to_cutoff": cutoff_equal_selected,
        },
        "eligible_population_sizes": {k: len(vv) for k, vv in eligible.items()},
        "reference": reference,
        "runtime": {
            "elapsed_seconds": time.time() - start,
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "threadpool_info": threadpool_info(),
            "thread_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]},
            "pip_freeze": pip_freeze,
        },
        "artifacts": {},
    }
    (args.out / "diagnostic_result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    for path in sorted(args.out.iterdir()):
        if path.name == "diagnostic_result.json":
            continue
        result["artifacts"][path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    (args.out / "diagnostic_result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({
        "run_label": args.run_label,
        "n_jobs": args.n_jobs,
        "audit_pr_auc": audit_pr,
        "audit_roc_auc": audit_roc,
        "selected_hash": selected_hash,
        "repeated_primary": reference["5-19"]["repeated_entity_ids"],
        "primary_excess_pp": reference["5-19"]["excess_pp"],
        "output": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
