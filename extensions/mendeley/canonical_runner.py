#!/usr/bin/env python3
"""Versioned canonical reconstruction of the 12-run Mendeley experiment.

This is a new, provenance-rich reconstruction. It does not overwrite or claim
identity with the historical supplied outputs. Scientific settings follow the
declared frozen post-confirmatory protocol; RF/LGBM use its n_jobs=4 setting.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_info


CANONICAL_ID = "MENDELEY_CANONICAL_RECONSTRUCTION_V1_20261027"
SEEDS = [20260916, 101, 202, 303]
FAMILIES = ["LR", "RF", "LGBM"]


def load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def metric_pair(y, scores):
    if len(np.unique(y)) < 2:
        return {"pr_auc": None, "roc_auc": None}
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }


def canonical_model_hash(family, model, scaler=None):
    h = hashlib.sha256()
    if family == "LR":
        for arr in (model.classes_, model.coef_, model.intercept_, scaler.mean_, scaler.scale_, scaler.var_):
            x = np.ascontiguousarray(arr)
            h.update(str(x.dtype).encode()); h.update(str(x.shape).encode()); h.update(x.tobytes())
    elif family == "RF":
        for est in model.estimators_:
            tree = est.tree_
            for arr in (tree.children_left, tree.children_right, tree.feature, tree.threshold,
                        tree.value, tree.n_node_samples, tree.weighted_n_node_samples):
                x = np.ascontiguousarray(arr)
                h.update(str(x.dtype).encode()); h.update(str(x.shape).encode()); h.update(x.tobytes())
    else:
        dump = model.booster_.dump_model()
        h.update(json.dumps(dump, sort_keys=True, separators=(",", ":"), default=str).encode())
    return h.hexdigest()


def model_input_hash(diag, array, indices):
    return diag.hash_array_rows(array, np.asarray(indices, dtype=np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-root", type=pathlib.Path, required=True)
    ap.add_argument("--diagnostic-helper", type=pathlib.Path, required=True)
    ap.add_argument("--input", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing existing output directory: {args.out}")
    args.out.mkdir(parents=True)

    sys.path.insert(0, str(args.research_root / "src"))
    frozen = load_module(args.research_root / "run_mendeley_external.py", "frozen_mendeley_runner")
    diag = load_module(args.diagnostic_helper, "rf303_diagnostic_helpers")
    protocol_path = args.research_root / "protocol" / "MENDELEY_POSTCONFIRMATORY_V1_FROZEN.json"
    protocol = json.loads(protocol_path.read_text())
    protocol_hash = diag.sha256_file(protocol_path)
    source_hash = diag.sha256_file(args.input)
    if protocol_hash != frozen.EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError("protocol hash mismatch")
    if source_hash != protocol["source_sha256"]:
        raise RuntimeError("source hash mismatch")

    try:
        pip_freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True, stderr=subprocess.STDOUT
        ).splitlines()
    except Exception as exc:
        pip_freeze = [f"ERROR: {exc}"]
    environment = {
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
        "lightgbm": __import__("lightgbm").__version__,
        "joblib": joblib.__version__,
        "threadpool_info": threadpool_info(),
        "thread_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]},
        "pip_freeze": pip_freeze,
    }

    load_start = time.time()
    df = pd.read_csv(args.input, low_memory=False, dtype={"transaction_id": "string", "customer_id": "string"})
    ts = pd.to_datetime(df.timestamp, utc=True, errors="raise")
    dates = ts.dt.strftime("%Y-%m-%d")
    train = dates.between(*protocol["chronology"]["train"])
    valid = dates.between(*protocol["chronology"]["validation"])
    audit = dates.between(*protocol["chronology"]["audit"])
    if int((train | valid | audit).sum()) != len(df):
        raise RuntimeError("split leaves rows out")
    t, v, a = train.to_numpy(), valid.to_numpy(), audit.to_numpy()
    y = df.is_fraud.to_numpy(dtype=np.int8)
    split_indices = {"train": np.flatnonzero(t), "validation": np.flatnonzero(v), "audit": np.flatnonzero(a)}
    legit_audit = df.loc[audit & (df.is_fraud == 0)].copy().reset_index(drop=True)
    aug, cuts = frozen.resolve_reference_config(legit_audit, df.loc[train & (df.is_fraud == 0), "amount"])
    exp = aug.customer_id.value_counts()
    eligible = {
        "2-4": exp[(exp >= 2) & (exp <= 4)].index.tolist(),
        "5-19": exp[(exp >= 5) & (exp <= 19)].index.tolist(),
        "20+": exp[exp >= 20].index.tolist(),
    }

    # Reproduce the frozen matrix construction while retaining vocabulary and hashes.
    numeric_frame = pd.DataFrame({
        "log1p_amount": np.log1p(df.amount),
        "hour_utc": ts.dt.hour.astype("float32"),
        "day_of_week_utc": ts.dt.dayofweek.astype("float32"),
        "merchant_latitude": df.merchant_latitude.astype("float32"),
        "merchant_longitude": df.merchant_longitude.astype("float32"),
    })
    imputer = SimpleImputer(strategy="median").fit(numeric_frame[t])
    numeric = imputer.transform(numeric_frame).astype("float32")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    country = df["merchant_country"].fillna("__MISSING__").astype(str).to_numpy().reshape(-1, 1)
    encoder.fit(country[t])
    one_hot = encoder.transform(country)
    X = np.concatenate([numeric, one_hot], axis=1)
    # Assert exact equality with the frozen helper, then release the duplicate.
    frozen_X = frozen.get_matrices(df, t, v, a)
    if not np.array_equal(X, frozen_X):
        raise AssertionError("canonical feature construction differs from frozen helper")
    del frozen_X, numeric, one_hot, numeric_frame, country
    gc.collect()
    shared_matrix_hashes = {name: diag.hash_array_rows(X, idx) for name, idx in split_indices.items()}

    shared = {
        "canonical_id": CANONICAL_ID,
        "classification": "new reproducible post-confirmatory reconstruction; not the historical supplied registry",
        "source_sha256": source_hash,
        "protocol_sha256": protocol_hash,
        "frozen_runner_sha256": diag.sha256_file(args.research_root / "run_mendeley_external.py"),
        "canonical_runner_sha256": diag.sha256_file(pathlib.Path(__file__)),
        "diagnostic_helper_sha256": diag.sha256_file(args.diagnostic_helper),
        "environment": environment,
        "chronology": protocol["chronology"],
        "split_counts": {name: int(len(idx)) for name, idx in split_indices.items()},
        "split_label_counts": {
            name: {"legitimate": int(np.sum(y[idx] == 0)), "fraud": int(np.sum(y[idx] == 1))}
            for name, idx in split_indices.items()
        },
        "feature_matrix": {"shape": list(X.shape), "dtype": str(X.dtype), "split_hashes": shared_matrix_hashes},
        "feature_names": ["log1p_amount", "hour_utc", "day_of_week_utc", "merchant_latitude", "merchant_longitude"] +
                         [f"merchant_country={x}" for x in encoder.categories_[0].tolist()],
        "imputer_statistics": [float(x) for x in imputer.statistics_],
        "encoder_categories": [str(x) for x in encoder.categories_[0].tolist()],
        "amount_cutpoints": cuts,
        "eligible_population_sizes": {k: len(vv) for k, vv in eligible.items()},
        "resolved_strata": int(aug.final_stratum.nunique()),
        "strata_by_event_sha256": diag.canonical_text_hash(
            (str(aug.transaction_id.iloc[i]), str(aug.final_stratum.iloc[i]))
            for i in np.argsort(aug.transaction_id.astype(str).to_numpy(), kind="stable")
        ),
        "reference": {"replicates": 2000, "seed": 2026091601, "quantiles": [0.025, 0.975]},
        "load_and_shared_preparation_seconds": time.time() - load_start,
        "completed_runs": [],
    }
    (args.out / "canonical_manifest.json").write_text(json.dumps(shared, indent=2, default=str) + "\n")

    audit_ids_all = df.loc[a, "transaction_id"].astype(str).to_numpy()
    audit_labels_all = y[a]
    canonical_audit_order = np.argsort(audit_ids_all, kind="stable")
    ids = aug.transaction_id.astype(str).to_numpy()
    canonical_legit_order = np.argsort(ids, kind="stable")
    exposure_by_entity = exp.to_dict()

    for family in FAMILIES:
        for seed in SEEDS:
            run_name = f"{family}_{seed}"
            run_dir = args.out / "runs" / run_name
            run_dir.mkdir(parents=True)
            run_start = time.time()
            scaler = None
            if family == "LR":
                scaler = StandardScaler().fit(X[t])
                Xt, Xv, Xa = scaler.transform(X[t]), scaler.transform(X[v]), scaler.transform(X[a])
                model = LogisticRegression(
                    solver="saga", penalty="l2", C=1.0, max_iter=300, tol=0.001,
                    random_state=seed, n_jobs=4,
                )
            elif family == "RF":
                Xt, Xv, Xa = X[t], X[v], X[a]
                model = RandomForestClassifier(
                    n_estimators=300, max_depth=20, min_samples_leaf=5,
                    max_features="sqrt", n_jobs=4, random_state=seed,
                )
            else:
                Xt, Xv, Xa = X[t], X[v], X[a]
                model = LGBMClassifier(
                    n_estimators=500, num_leaves=31, min_child_samples=80,
                    learning_rate=0.07, random_state=seed, n_jobs=4, verbosity=-1,
                )
            input_hashes = {
                "train": diag.hash_array_rows(Xt, np.arange(len(Xt))),
                "validation": diag.hash_array_rows(Xv, np.arange(len(Xv))),
                "audit": diag.hash_array_rows(Xa, np.arange(len(Xa))),
            }
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if family == "LGBM":
                    model.fit(Xt, y[t], eval_set=[(Xv, y[v])], eval_metric="average_precision",
                              callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
                else:
                    model.fit(Xt, y[t])
            train_scores = model.predict_proba(Xt)[:, 1]
            validation_scores = model.predict_proba(Xv)[:, 1]
            audit_scores_all = model.predict_proba(Xa)[:, 1]
            legit_scores = audit_scores_all[audit_labels_all == 0]
            flags = frozen.build_flags(aug, legit_scores)
            K = int(flags.sum())
            rank_order = np.lexsort((ids, -legit_scores))
            selected_order = rank_order[:K]
            selected_ids = ids[selected_order]

            pd.DataFrame({
                "transaction_id": audit_ids_all[canonical_audit_order],
                "is_fraud": audit_labels_all[canonical_audit_order],
                "score": audit_scores_all[canonical_audit_order],
                "score_hex": [float(x).hex() for x in audit_scores_all[canonical_audit_order]],
            }).to_csv(run_dir / "audit_scores_all.csv", index=False)
            pd.DataFrame({
                "transaction_id": ids,
                "customer_id": aug.customer_id.astype(str).to_numpy(),
                "final_stratum": aug.final_stratum.astype(str).to_numpy(),
                "legitimate_exposure": [int(exposure_by_entity[x]) for x in aug.customer_id],
                "score": legit_scores,
                "score_hex": [float(x).hex() for x in legit_scores],
                "selected_flag": flags.astype(int),
            }).sort_values("transaction_id", kind="stable").to_csv(
                run_dir / "legitimate_audit_assignments.csv", index=False
            )
            pd.DataFrame({
                "selection_rank": np.arange(1, K + 1),
                "transaction_id": selected_ids,
                "customer_id": aug.customer_id.to_numpy()[selected_order],
                "final_stratum": aug.final_stratum.to_numpy()[selected_order],
                "score": legit_scores[selected_order],
                "score_hex": [float(x).hex() for x in legit_scores[selected_order]],
            }).to_csv(run_dir / "selected_events.csv", index=False)

            reference = {}
            for pop, entity_ids in eligible.items():
                reference[pop] = diag.diagnostic_reference(
                    entity_ids, aug.customer_id.to_numpy(), aug.final_stratum.to_numpy(), flags,
                    B=2000, seed=2026091601, population=pop.replace("+", "plus"), out=run_dir,
                )
                frozen_summary = frozen.run_conditional_reference(
                    entity_ids, aug.customer_id.to_numpy(), aug.final_stratum.to_numpy(), flags,
                    B=2000, seed=2026091601,
                )
                shared_ref = {k: reference[pop].get(k) for k in frozen_summary}
                if shared_ref != frozen_summary:
                    raise AssertionError(f"reference mismatch for {run_name}/{pop}")

            artifact = {"model": model, "scaler": scaler, "imputer": imputer, "encoder": encoder}
            joblib.dump(artifact, run_dir / "model_and_preprocessing.joblib", compress=3)
            cutoff = float(legit_scores[selected_order[-1]])
            run_record = {
                "schema": "MENDELEY_CANONICAL_RUN_V1",
                "canonical_id": CANONICAL_ID,
                "family": family,
                "seed": seed,
                "source_sha256": source_hash,
                "protocol_sha256": protocol_hash,
                "canonical_runner_sha256": shared["canonical_runner_sha256"],
                "environment": environment,
                "model_params": model.get_params(deep=False),
                "model_structure_sha256": canonical_model_hash(family, model, scaler),
                "model_input_hashes": input_hashes,
                "best_iteration": int(model.best_iteration_) if family == "LGBM" else None,
                "fit_warnings": [str(w.message) for w in caught],
                "metrics": {
                    "train": metric_pair(y[t], train_scores),
                    "validation": metric_pair(y[v], validation_scores),
                    "audit": metric_pair(audit_labels_all, audit_scores_all),
                },
                "selection": {
                    "legitimate_audit": int(len(aug)),
                    "n_select": K,
                    "tie_order": "descending score, ascending transaction_id",
                    "score_by_event_sha256": diag.canonical_text_hash(
                        (ids[i], float(legit_scores[i]).hex()) for i in canonical_legit_order
                    ),
                    "flag_by_event_sha256": diag.canonical_text_hash(
                        (ids[i], int(flags[i])) for i in canonical_legit_order
                    ),
                    "selected_event_ids_sha256": diag.canonical_text_hash((x,) for x in sorted(selected_ids)),
                    "cutoff_score": cutoff,
                    "cutoff_score_hex": cutoff.hex(),
                    "events_equal_to_cutoff": int(np.count_nonzero(legit_scores == cutoff)),
                    "selected_events_equal_to_cutoff": int(np.count_nonzero(legit_scores[selected_order] == cutoff)),
                },
                "reference": reference,
                "elapsed_seconds": time.time() - run_start,
                "artifacts": {},
            }
            for path in sorted(run_dir.iterdir()):
                if path.name == "run_result.json":
                    continue
                run_record["artifacts"][path.name] = {"bytes": path.stat().st_size, "sha256": diag.sha256_file(path)}
            (run_dir / "run_result.json").write_text(json.dumps(run_record, indent=2, default=str) + "\n")
            shared["completed_runs"].append(run_name)
            (args.out / "canonical_manifest.json").write_text(json.dumps(shared, indent=2, default=str) + "\n")
            print(json.dumps({
                "run": run_name,
                "primary_repeated": reference["5-19"].get("repeated_entities"),
                "primary_excess_pp": reference["5-19"].get("excess_pp"),
                "selected_hash": run_record["selection"]["selected_event_ids_sha256"],
                "seconds": run_record["elapsed_seconds"],
            }), flush=True)
            del model, artifact, Xt, Xv, Xa, train_scores, validation_scores, audit_scores_all, legit_scores, flags
            if scaler is not None:
                del scaler
            gc.collect()

    shared["complete"] = len(shared["completed_runs"]) == 12
    shared["completed_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    (args.out / "canonical_manifest.json").write_text(json.dumps(shared, indent=2, default=str) + "\n")
    print(json.dumps({"canonical_id": CANONICAL_ID, "complete": shared["complete"], "runs": len(shared["completed_runs"])}))


if __name__ == "__main__":
    main()
