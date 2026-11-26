#!/usr/bin/env python3
"""Persistence for one scored CardSim run (DESIGN sections 2 and 5). Frozen selection/context/statistic semantics; reference via a kernel that makes the
identical RNG calls as frozen simulate_context_reference (verified with --parity against the frozen function, all 2,000 draws).
Modes:
  --run FAMILY SEED       : compute populations 5-19 (primary), 2-4, 20+ from saved audit scores
  --negative-control SEED : uniform random scores (numpy default_rng(SEED)) instead of model scores
  --parity FAMILY SEED    : frozen simulate_context_reference vs kernel on the primary population (no result reported beyond equality)
Usage: python -I -B persistence_run.py --repo REPO --tmp NEW_TMP --data PARQUET --scores-dir DIR --out JSON [--draws-dir DIR] (--run F S | --negative-control S | --parity F S)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from frozen_import import materialise, assert_loaded_from

HIER = [("calendar_day", "six_hour_block", "amount_bin", "coarse_context"), ("calendar_day", "six_hour_block", "amount_bin"), ("calendar_day", "six_hour_block"), ("calendar_day",)]
POPS = {"primary_5_19": (5, 19), "sens_2_4": (2, 4), "sens_20_plus": (20, None)}
B, SEED_REF, SEED_BOOT = 2000, 2026091601, 2026091602
OP = {"type": "exact_legitimate_fraction", "fraction": 0.02, "exact_budget_k_rounding": "nearest_integer_half_up"}


def kernel_reference(stratum: pd.Series, flags: np.ndarray, ent_codes: np.ndarray, n_ent: int, eligible_masks: dict, replicates=B, seed=SEED_REF):
    """Identical RNG call sequence to frozen simulate_context_reference; statistic evaluated for several populations per reallocation."""
    working = pd.DataFrame({"s": stratum.to_numpy()})
    positions = [idx.to_numpy() for idx in working.groupby("s").groups.values()]
    rng = np.random.default_rng(seed)
    out = {k: np.empty(replicates) for k in eligible_masks}
    for b in range(replicates):
        re = flags.copy()
        for g in positions:
            re[g] = rng.permutation(flags[g])
        rep = np.bincount(ent_codes, weights=re, minlength=n_ent) >= 2
        for k, m in eligible_masks.items():
            out[k][b] = rep[m].sum() / m.sum() if m.sum() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("repo", "tmp", "data", "scores_dir", "out"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=Path, required=True, dest=k)
    ap.add_argument("--draws-dir", type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", nargs=2); g.add_argument("--negative-control", type=int); g.add_argument("--parity", nargs=2)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("refusing to overwrite")
    t0 = time.time()
    prov = materialise(a.repo, a.tmp); sys.path.insert(0, str(a.tmp))
    from fp_persistence.temporal import make_temporal_split
    from fp_persistence.null_reference import fit_training_amount_bins, apply_amount_bins, build_context_strata, simulate_context_reference
    from fp_persistence.operating_point import select_exact_legitimate_fraction
    from fp_persistence.persistence import compute_repeat_fp_by_entity, compute_persistence_summary
    assert_loaded_from(a.tmp)
    df = pd.read_parquet(a.data, columns=["event_id", "date_time", "payer_id", "amount", "remote", "credit_card", "fraud"])
    ts = pd.to_datetime(df["date_time"])
    sp = make_temporal_split(ts, audit_days=31, validation_days=31)
    bins = fit_training_amount_bins(df.loc[sp.training & (df["fraud"] == 0), "amount"])
    au = df.loc[sp.audit].copy()
    if a.negative_control is not None:
        au["__score"] = np.random.default_rng(a.negative_control).random(len(au)); label = f"negative_control_uniform_seed{a.negative_control}"
    else:
        fam, seed = (a.run or a.parity)
        arr = np.load(a.scores_dir / f"scores_{fam}_{seed}_audit.npy")
        m = pd.Series(arr[1], index=arr[0].astype(np.int64))
        if len(m) != len(au) or not m.index.isin(au["event_id"]).all():
            raise SystemExit("score/audit mismatch")
        au["__score"] = m.loc[au["event_id"].to_numpy()].to_numpy(); label = f"{fam}_{seed}"
    au["__legit"] = au["fraud"].eq(0)
    sel = select_exact_legitimate_fraction(au, score_column="__score", legitimate_column="__legit", transaction_id_column="event_id", operating_point_config=OP)
    leg = au.loc[au["__legit"]].copy()
    lts = ts[leg.index]
    ctx = pd.DataFrame(index=leg.index)
    ctx["calendar_day"] = lts.dt.strftime("%Y-%m-%d"); ctx["six_hour_block"] = (lts.dt.hour // 6).astype("int8")
    ctx["amount_bin"] = apply_amount_bins(leg["amount"], bins)
    ctx["coarse_context"] = "r" + leg["remote"].astype(int).astype(str) + "c" + leg["credit_card"].astype(int).astype(str)
    strata = build_context_strata(ctx, hierarchy=HIER, minimum_stratum_size=20)
    tx = leg[["payer_id", "event_id"]].copy(); tx["legitimate"] = True
    tx["false_positive"] = tx["event_id"].isin(set(sel.transaction_ids)).astype("int8"); tx = tx.join(strata[["final_stratum_id"]])
    work = tx.reset_index(drop=True)
    codes, uniq = pd.factorize(work["payer_id"], sort=True)
    expo = np.bincount(codes, minlength=len(uniq))
    flags = work["false_positive"].to_numpy().astype(np.int64)
    masks = {k: (expo >= lo) & (True if hi is None else expo <= hi) for k, (lo, hi) in POPS.items()}
    res = {"label": label, "N_legit": int(len(leg)), "K": sel.k, "frozen_commit": prov["commit"],
           "context": {"final_strata": int(strata["final_stratum_id"].nunique()),
                       "rows_by_level": {str(k): int(v) for k, v in strata["fallback_level"].value_counts().sort_index().items()},
                       "strata_with_any_fp": int(work.groupby("final_stratum_id")["false_positive"].max().sum()),
                       "strata_with_fp_and_non_fp": int(((work.groupby("final_stratum_id")["false_positive"].agg(["min", "max"]).pipe(lambda x: (x["min"] == 0) & (x["max"] == 1)))).sum())}}
    if a.parity:
        lo, hi = POPS["primary_5_19"]
        def stat(c):
            e = compute_repeat_fp_by_entity(c, entity_column="payer_id", legitimate_column="legitimate", false_positive_column="false_positive",
                                            exposure_min=lo, exposure_max=hi, minimum_false_positives=2)
            return compute_persistence_summary(e).proportion
        fr = simulate_context_reference(tx, stratum_column="final_stratum_id", false_positive_column="false_positive", statistic=stat, replicates=B, rng_seed=SEED_REF)
        kr = kernel_reference(work["final_stratum_id"], flags, codes, len(uniq), {"p": masks["primary_5_19"]})["p"]
        fa = np.asarray(fr.replicates)
        res["parity"] = {"draws": B, "identical_all_draws": bool(np.array_equal(fa, kr)), "max_abs_diff": float(np.max(np.abs(fa - kr))),
                         "frozen_expectation": fr.expectation, "kernel_expectation": float(kr.mean()), "frozen_interval": list(fr.interval_95),
                         "kernel_interval": [float(x) for x in np.quantile(kr, [.025, .975])]}
        res["PASS"] = res["parity"]["identical_all_draws"]
    else:
        draws = kernel_reference(work["final_stratum_id"], flags, codes, len(uniq), masks)
        rep_obs = np.bincount(codes, weights=flags, minlength=len(uniq)) >= 2
        rng = np.random.default_rng(SEED_BOOT)
        res["populations"] = {}
        for k, msk in masks.items():
            n = int(msk.sum())
            if n == 0:
                res["populations"][k] = {"status": "NOT_ESTIMABLE", "eligible": 0}; continue
            kobs = int(rep_obs[msk].sum()); d = draws[k]; kd = np.rint(d * n).astype(int)
            fl = rep_obs[msk].astype(float)
            boot = fl[rng.integers(0, n, size=(2000, n))].mean(axis=1)
            res["populations"][k] = {"status": "ESTIMABLE", "eligible": n, "repeat_n": kobs, "observed": kobs / n, "reference_mean": float(d.mean()),
                                     "excess_pp": (kobs / n - float(d.mean())) * 100, "reference_band_95_descriptive": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                                     "n_ref_ge_obs": int((kd >= kobs).sum()), "p_mc_one_sided": (1 + int((kd >= kobs).sum())) / (B + 1),
                                     "observed_share_bootstrap95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                                     "fp_events_in_population": int(flags[msk[codes]].sum())}
            if a.draws_dir:
                np.save(a.draws_dir / f"draws_{label}_{k}.npy", d)
        # independent recount (plain pandas, no frozen code)
        cnt = leg.groupby("payer_id").size(); fpc = leg.assign(f=leg["event_id"].isin(set(sel.transaction_ids))).groupby("payer_id")["f"].sum()
        e519 = cnt[(cnt >= 5) & (cnt <= 19)].index
        res["independent_recount"] = {"K_equals": sel.k == (len(leg) + 25) // 50, "N_5_19": int(len(e519)), "repeat_5_19": int((fpc.loc[e519] >= 2).sum()),
                                      "selected_all_legit": bool(leg["event_id"].isin(set(sel.transaction_ids)).sum() == sel.k)}
    res["elapsed_s"] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
