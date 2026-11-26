#!/usr/bin/env python3
"""Fit ONE frozen-registry model on the CardSim primary data and write model-health diagnostics (no persistence).
Scores (event_id, score) for validation and audit are saved to --private-dir. Watchdog: 8 GiB RSS, 30 min wall.
Usage: python -I -B fit_model.py --repo REPO --tmp NEW_TMP --data PARQUET --family {LogisticRegression,RandomForest,LGBM-Base} --seed S --out JSON --private-dir DIR
"""
import argparse, hashlib, json, os, resource, sys, threading, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from frozen_import import materialise, assert_loaded_from

NUMERIC = ("amount", "distance")
CATEGORICAL = ("credit_card", "remote", "event_hour", "event_day_of_week", "event_month")
LIMIT_GIB, WALL_S = 8.0, 1800


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)


def guard(note, t0):
    while True:
        time.sleep(3)
        if peak() > LIMIT_GIB or time.time() - t0 > WALL_S:
            Path(note).write_text(json.dumps({"KILLED_BY_GUARD": True, "peak_rss_gib": round(peak(), 2), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            os._exit(99)


def main():
    ap = argparse.ArgumentParser()
    for k in ("repo", "tmp", "data", "out", "private_dir"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=Path, required=True, dest=k)
    ap.add_argument("--family", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("refusing to overwrite")
    t0 = time.time(); threading.Thread(target=guard, args=(str(a.out) + ".guard.json", t0), daemon=True).start()
    prov = materialise(a.repo, a.tmp); sys.path.insert(0, str(a.tmp))
    from fp_persistence.temporal import make_temporal_split
    from fp_persistence.features import derive_common_temporal_features
    from fp_persistence.model_registry import build_rq1_model_registry, fit_binary_model
    from fp_persistence.operating_point import select_exact_legitimate_fraction
    from sklearn.metrics import average_precision_score, roc_auc_score
    assert_loaded_from(a.tmp)
    df = pd.read_parquet(a.data)
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = pd.concat([df, derive_common_temporal_features(df["date_time"])], axis=1)
    sp = make_temporal_split(df["date_time"], audit_days=31, validation_days=31)
    tr, va, au = df.loc[sp.training], df.loc[sp.validation], df.loc[sp.audit]
    spec = next(s for s in build_rq1_model_registry() if s.family == a.family and s.seed == a.seed)
    t1 = time.time()
    fitted = fit_binary_model(spec, tr, tr["fraud"], va, va["fraud"], numeric_features=NUMERIC, categorical_features=CATEGORICAL)
    fit_s = time.time() - t1
    sv, sa = fitted.predict_scores(va), fitted.predict_scores(au)
    yv, ya = va["fraud"].to_numpy(), au["fraud"].to_numpy()
    np.save(a.private_dir / f"scores_{a.family}_{a.seed}_audit.npy", np.stack([au["event_id"].to_numpy().astype("f8"), sa]))
    np.save(a.private_dir / f"scores_{a.family}_{a.seed}_validation.npy", np.stack([va["event_id"].to_numpy().astype("f8"), sv]))
    w = au.assign(__score=sa, __legit=(ya == 0))
    op = {"type": "exact_legitimate_fraction", "fraction": 0.02, "exact_budget_k_rounding": "nearest_integer_half_up"}
    sel = select_exact_legitimate_fraction(w, score_column="__score", legitimate_column="__legit", transaction_id_column="event_id", operating_point_config=op)
    leg = w.loc[w["__legit"]]
    s_sorted = np.sort(leg["__score"].to_numpy())[::-1]; s_k = s_sorted[sel.k - 1]
    above = int((leg["__score"] > s_k).sum()); tied = int((leg["__score"] == s_k).sum())
    rev = set(leg.sort_values(["__score", "event_id"], ascending=[False, False], kind="mergesort").iloc[:sel.k]["event_id"])
    changed = len(set(sel.transaction_ids) ^ rev) // 2
    shuf = w.sample(frac=1.0, random_state=12345)
    sel2 = select_exact_legitimate_fraction(shuf, score_column="__score", legitimate_column="__legit", transaction_id_column="event_id", operating_point_config=op)
    est = fitted.estimator
    bi = int(getattr(est, "best_iteration_", 0) or 0) if a.family == "LGBM-Base" else None
    oracle = None
    if a.family == "LGBM-Base" and a.seed == 20260916:
        oracle = {"validation_roc_auc_of_generator_posterior_odds": float(roc_auc_score(yv, va["oracle_posterior_odds"])),
                  "validation_pr_auc_of_generator_posterior_odds": float(average_precision_score(yv, va["oracle_posterior_odds"])),
                  "note": "diagnostic only; label = global top-1% of these odds; never a feature"}
    res = {"family": a.family, "seed": a.seed, "params": dict(spec.parameters), "fit_s": round(fit_s, 1),
           "partitions": {"training": [int(len(tr)), int(tr["fraud"].sum())], "validation": [int(len(va)), int(yv.sum())], "audit": [int(len(au)), int(ya.sum())]},
           "best_iteration": bi, "rounds_evaluated": (len(est.evals_result_["valid_0"]["binary_logloss"]) if a.family == "LGBM-Base" else None),
           "active_features": {"numeric": list(fitted.preprocessor.numeric_features), "categorical": list(fitted.preprocessor.categorical_features)},
           "validation": {"prevalence": float(yv.mean()), "pr_auc": float(average_precision_score(yv, sv)), "roc_auc": float(roc_auc_score(yv, sv))},
           "audit": {"prevalence": float(ya.mean()), "pr_auc": float(average_precision_score(ya, sa)), "roc_auc": float(roc_auc_score(ya, sa)),
                     "finite": int(np.isfinite(sa).sum()), "n": int(sa.size), "unique_legit_scores": int(leg["__score"].nunique()),
                     "score_sha256": hashlib.sha256(np.ascontiguousarray(sa, "<f8").tobytes()).hexdigest()},
           "selection": {"N_legit": int(len(leg)), "K": sel.k, "score_at_K": float(s_k), "strictly_above": above, "tied_with_K": tied,
                         "tie_selected": sel.k - above, "reverse_tiebreak_changed": changed, "reverse_tiebreak_changed_share_of_K": changed / sel.k,
                         "selection_invariant_to_row_shuffle": set(sel.transaction_ids) == set(sel2.transaction_ids),
                         "selected_sha256": hashlib.sha256("\n".join(map(str, sel.transaction_ids)).encode()).hexdigest()},
           "oracle_diagnostic": oracle, "peak_rss_gib": round(peak(), 2), "elapsed_s": round(time.time() - t0, 1), "frozen_commit": prov["commit"]}
    v, au_ = res["validation"], res["audit"]; s = res["selection"]
    res["gates"] = {"D1_fit_ok": True, "D2_best_iteration_gt_5": (bi > 5) if bi is not None else "n/a",
                    "D3_val_roc_ge_0.70": v["roc_auc"] >= 0.70, "D4_unique_ge_1000": au_["unique_legit_scores"] >= 1000,
                    "D5_ties_le_1pct_K": s["tied_with_K"] <= 0.01 * s["K"], "D6_shuffle_invariant": s["selection_invariant_to_row_shuffle"],
                    "near_deterministic_flag_val_pr_ge_0.99": v["pr_auc"] >= 0.99}
    a.out.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
