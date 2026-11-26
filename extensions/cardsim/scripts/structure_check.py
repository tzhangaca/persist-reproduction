#!/usr/bin/env python3
"""Structure-only checks (DESIGN section 3, S1-S5 + context occupancy). No model, no flags, no persistence.
Uses frozen make_temporal_split, fit_training_amount_bins, apply_amount_bins, build_context_strata (from git blobs).
Usage: python -I -B structure_check.py --repo REPO --tmp NEW_TMP --data PARQUET --out JSON
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from frozen_import import materialise, assert_loaded_from

HIER = [("calendar_day", "six_hour_block", "amount_bin", "coarse_context"), ("calendar_day", "six_hour_block", "amount_bin"), ("calendar_day", "six_hour_block"), ("calendar_day",)]


def bucket(v):
    return "0-1" if v <= 1 else "2-4" if v <= 4 else "5-19" if v <= 19 else "20+"


def coarse(df):
    return "r" + df["remote"].astype(int).astype(str) + "c" + df["credit_card"].astype(int).astype(str)


def main():
    ap = argparse.ArgumentParser()
    for k in ("repo", "tmp", "data", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    prov = materialise(a.repo, a.tmp); sys.path.insert(0, str(a.tmp))
    from fp_persistence.temporal import make_temporal_split
    from fp_persistence.null_reference import fit_training_amount_bins, apply_amount_bins, build_context_strata
    assert_loaded_from(a.tmp)
    df = pd.read_parquet(a.data)
    r = {"rows": len(df), "columns": list(df.columns), "nulls": {c: int(v) for c, v in df.isna().sum().items() if v}}
    ts = pd.to_datetime(df["date_time"])
    r["chronology"] = {"first": str(ts.min()), "last": str(ts.max()), "distinct_days": int(ts.dt.normalize().nunique()),
                       "sorted_after_stable_sort": bool(ts.is_monotonic_increasing), "date_equals_date_time_day": bool((pd.to_datetime(df["date"]) == ts.dt.normalize()).all())}
    r["labels"] = {str(k): int(v) for k, v in df["fraud"].value_counts().items()}
    mo = ts.dt.to_period("M").astype(str)
    g = df.groupby(mo)
    r["by_month"] = {m: {"rows": int(len(x)), "fraud": int(x["fraud"].sum()), "payers": int(x["payer_id"].nunique())} for m, x in g}
    months_per_payer = df.assign(m=mo).groupby("payer_id")["m"].nunique()
    r["payer_persistence"] = {"payers": int(df["payer_id"].nunique()), "months_per_payer_quantiles": months_per_payer.quantile([0, .1, .5, .9, 1]).to_dict()}
    sp = make_temporal_split(ts, audit_days=31, validation_days=31)
    day = ts.dt.normalize()
    r["split"] = {n: {"first": str(day[m].min().date()), "last": str(day[m].max().date()), "rows": int(m.sum()), "fraud": int(df.loc[m, "fraud"].sum())}
                  for n, m in (("training", sp.training), ("validation", sp.validation), ("audit", sp.audit))}
    au = df.loc[sp.audit]; leg = au.loc[au["fraud"] == 0]
    expo = leg.groupby("payer_id").size().reindex(au["payer_id"].unique(), fill_value=0)
    b = expo.map(bucket).value_counts()
    r["audit_exposure"] = {"entities": int(len(expo)), "buckets": {k: int(b.get(k, 0)) for k in ("0-1", "2-4", "5-19", "20+")},
                           "quantiles": expo.quantile([.1, .25, .5, .75, .9]).to_dict(), "legit": int(len(leg)), "K": int((len(leg) + 25) // 50)}
    # planning-only binomial expectation (NOT power; ignores fixed-K stratified reallocation and score structure)
    q = r["audit_exposure"]["K"] / len(leg)
    n519 = expo[(expo >= 5) & (expo <= 19)].to_numpy()
    p = 1 - binom.cdf(1, n519, q)
    r["planning_binomial_5_19"] = {"q": q, "E_repeat": float(p.sum()), "SD_repeat": float(np.sqrt((p * (1 - p)).sum())), "N": int(len(n519)),
                                   "note": "planning heuristic only; not a power calculation"}
    trl = df.loc[sp.training & (df["fraud"] == 0), "amount"]
    bins = fit_training_amount_bins(trl)
    ctx = pd.DataFrame(index=leg.index)
    lts = ts[leg.index]
    ctx["calendar_day"] = lts.dt.strftime("%Y-%m-%d"); ctx["six_hour_block"] = (lts.dt.hour // 6).astype("int8")
    ctx["amount_bin"] = apply_amount_bins(leg["amount"], bins); ctx["coarse_context"] = coarse(leg)
    res = build_context_strata(ctx, hierarchy=HIER, minimum_stratum_size=20)
    lv = res["fallback_level"].value_counts().to_dict()
    r["context"] = {"amount_cutpoints": list(bins.cutpoints), "rows_by_level": {str(k): int(v) for k, v in sorted(lv.items())},
                    "final_strata": int(res["final_stratum_id"].nunique()), "min_final_stratum": int(res["final_stratum_size"].min()),
                    "share_rows_day_only_fallback": float((res["fallback_level"] == 4).mean())}
    r["frozen_commit"] = prov["commit"]
    a.out.write_text(json.dumps(r, indent=1, default=str) + "\n"); print(json.dumps(r, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
