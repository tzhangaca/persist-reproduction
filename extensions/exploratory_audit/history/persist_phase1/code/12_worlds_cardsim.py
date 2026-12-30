"""New CardSim worlds: the public simulator with new seeds, 10,000 payers, 365 days. The saved V22 world is not used here.
Usage: python 12_worlds_cardsim.py <reproduction_package_dir> <cardsim_checkout> <out_dir> <first_seed> <last_seed>"""
import sys, os, time, numpy as np, pandas as pd
pkg, src, out, a, b = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); sys.path[:0] = [os.path.join(pkg, "frozen_repo", "src"), src]; os.makedirs(out, exist_ok=True)
from cardsim import Cardsim
from fp_persistence.temporal import make_temporal_split
from fp_persistence.features import derive_common_temporal_features
from fp_persistence.model_registry import build_rq1_model_registry, fit_binary_model
DAY = 86400; reg = {(m.family, m.seed): m for m in build_rq1_model_registry()}
def history(e, sec, ids, amt):
    o = np.lexsort((ids, sec, e)); es, ss = e[o], sec[o]; cs = np.r_[0, np.cumsum(amt[o])]; key = es.astype("int64")*10**11+ss; F = {}; first = np.searchsorted(es, es, side="left"); k = np.arange(len(e))
    for w in (1, 7, 30):
        lo = np.maximum(np.searchsorted(key, key-w*DAY, side="right"), first); n = np.empty(len(e)); m = np.empty(len(e)); n[o] = k-lo; m[o] = cs[k]-cs[lo]; F[f"cust_n_{w}d"] = n; F[f"cust_ratio_{w}d"] = amt/np.where(n > 0, m/np.maximum(n, 1), amt).clip(.01)
    return F
for seed in range(a, b+1):
    f = os.path.join(out, f"cardsim_{seed}.npz")
    if os.path.exists(f): continue
    t0 = time.time(); D = Cardsim(seed=seed, dcpc_folder=os.path.join(src, "cardsim", "dcpc"), log_level="WARNING").simulate(n_payers=10000, n_days=365, start_date="2023-01-01")
    D = D.sort_values(["date_time", "payer_id", "payee_id", "amount"], kind="mergesort").reset_index(drop=True); D["event_id"] = np.arange(len(D)); D["date_time"] = pd.to_datetime(D.date_time); sec = D.date_time.values.astype("datetime64[s]").astype("int64")
    H = history(pd.factorize(D.payer_id, sort=True)[0], sec, D.event_id.values, D.amount.values.astype(float))
    for k, v in H.items(): D[k] = v
    D = pd.concat([D, derive_common_temporal_features(D.date_time)], axis=1); sp = make_temporal_split(D.date_time, audit_days=31, validation_days=31); tr, va, au = D[sp.training], D[sp.validation], D[sp.audit]; S = {}
    for name, num in (("base", ("amount", "distance")), ("customer", ("amount", "distance", *H))):
        m = fit_binary_model(reg[("LGBM-Base", 101)], tr, tr.fraud, va, va.fraud, numeric_features=num, categorical_features=("credit_card", "remote", "event_hour", "event_day_of_week", "event_month")); S[f"{name}_au"] = m.predict_scores(au); S[f"{name}_va"] = m.predict_scores(va)
    pc = pd.factorize(D.payer_id, sort=True)[0]
    for k, x in (("au", au), ("va", va)): S.update({f"cust_{k}": pc[x.index], f"t_{k}": x.date_time.values.astype("datetime64[s]").astype("int64"), f"amt_{k}": x.amount.values.astype(float), f"y_{k}": x.fraud.values.astype(int), f"id_{k}": x.event_id.values, f"ctx_{k}": x.remote.values.astype(int)*2+x.credit_card.values.astype(int)})
    np.savez(f, **S); print("cardsim", seed, len(D), "rows", round(time.time()-t0), "s", flush=True)
