"""New Handbook-style worlds. Same rules and sizes as the public Fraud Detection Handbook simulator, rewritten with arrays and with new random seeds
(the public generator fixes its seeds by customer number, so it can only ever produce one world). The saved V22 world is not used here.
Usage: python 11_worlds_fdh.py <reproduction_package_dir> <out_dir> <first_seed> <last_seed>"""
import sys, os, time, json, numpy as np, pandas as pd
pkg, out, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); sys.path.insert(0, os.path.join(pkg, "frozen_repo", "src")); os.makedirs(out, exist_ok=True)
from fp_persistence.temporal import make_temporal_split
from fp_persistence.features import derive_common_temporal_features
from fp_persistence.model_registry import build_rq1_model_registry, fit_binary_model
NC, NT, ND, DAY = 5000, 10000, 183, 86400

def world(seed):
    g = np.random.default_rng(seed); cx, cy = g.uniform(0, 100, (2, NC)); mean = g.uniform(5, 100, NC); rate = g.uniform(0, 4, NC); tx, ty = g.uniform(0, 100, (2, NT))
    near = [np.flatnonzero((tx-x)**2+(ty-y)**2 < 25) for x, y in zip(cx, cy)]; nn = np.array([len(v) for v in near]); flat = np.concatenate(near); off = np.r_[0, np.cumsum(nn)][:-1]
    n = g.poisson(rate[:, None], (NC, ND)); c, d = np.repeat(np.repeat(np.arange(NC), ND), n.ravel()), np.repeat(np.tile(np.arange(ND), NC), n.ravel())
    s = g.normal(DAY/2, 20000, len(c)).astype(int); keep = (s > 0) & (s < DAY) & (nn[c] > 0); c, d, s = c[keep], d[keep], s[keep]
    amt = g.normal(mean[c], mean[c]/2); neg = amt < 0; amt[neg] = g.uniform(0, 2*mean[c[neg]]); amt = np.round(amt, 2); t = flat[off[c]+(g.random(len(c))*nn[c]).astype(int)]
    o = np.argsort(d*DAY+s, kind="stable"); c, d, s, amt, t = c[o], d[o], s[o], amt[o], t[o]; y = (amt > 220).astype(int); sc = y.copy()
    for k in range(ND):                                                   # scenario 2: two terminals a day, everything there is fraud for 28 days
        m = np.isin(t, g.choice(NT, 2, replace=False)) & (d >= k) & (d < k+28); y[m] = 1; sc[m] = 2
    ep = []
    for k in range(ND):                                                   # scenario 3: three customers a day, one third of their payments x5 for 14 days
        who = g.choice(NC, 3, replace=False); m = np.flatnonzero(np.isin(c, who) & (d >= k) & (d < k+14)); pick = g.choice(m, len(m)//3, replace=False) if len(m) else m
        amt[pick] *= 5; y[pick] = 1; sc[pick] = 3; ep += [(w, k) for w in who]
    D = pd.DataFrame(dict(TRANSACTION_ID=np.arange(len(c)), CUSTOMER_ID=c, TERMINAL_ID=t, TX_AMOUNT=amt, TX_FRAUD=y, SCEN=sc)); D["TX_DATETIME"] = pd.Timestamp("2018-04-01")+pd.to_timedelta(d*DAY+s, unit="s")
    return D, np.array(ep)

def history(D):
    sec = D.TX_DATETIME.values.astype("datetime64[s]").astype("int64"); e = D.CUSTOMER_ID.values; amt = D.TX_AMOUNT.values; o = np.lexsort((D.TRANSACTION_ID.values, sec, e)); es, ss = e[o], sec[o]; cs = np.r_[0, np.cumsum(amt[o])]; key = es.astype("int64")*10**11+ss; F = {}
    first = np.searchsorted(es, es, side="left"); b = np.arange(len(e))
    for w in (1, 7, 30):
        a = np.maximum(np.searchsorted(key, key-w*DAY, side="right"), first); n = np.empty(len(e)); m = np.empty(len(e)); n[o] = b-a; m[o] = cs[b]-cs[a]
        F[f"cust_n_{w}d"] = n; F[f"cust_ratio_{w}d"] = amt/np.where(n > 0, m/np.maximum(n, 1), amt).clip(.01)
    return pd.DataFrame(F, index=D.index)

reg = {(m.family, m.seed): m for m in build_rq1_model_registry()}; CAT = ("event_hour", "event_day_of_week", "event_month")
for seed in range(a, b+1):
    f = os.path.join(out, f"fdh_{seed}.npz")
    if os.path.exists(f): continue
    t0 = time.time(); D, ep = world(seed); H = history(D); D = pd.concat([D, derive_common_temporal_features(D.TX_DATETIME), H], axis=1); sp = make_temporal_split(D.TX_DATETIME, audit_days=31, validation_days=31); tr, va, au = D[sp.training], D[sp.validation], D[sp.audit]; S = {}
    for name, num in (("base", ("TX_AMOUNT",)), ("customer", ("TX_AMOUNT", *H.columns))):
        m = fit_binary_model(reg[("LGBM-Base", 101)], tr, tr.TX_FRAUD, va, va.TX_FRAUD, numeric_features=num, categorical_features=CAT); S[f"{name}_au"] = m.predict_scores(au); S[f"{name}_va"] = m.predict_scores(va)
    for k, x in (("au", au), ("va", va)): S.update({f"cust_{k}": x.CUSTOMER_ID.values, f"t_{k}": x.TX_DATETIME.values.astype("datetime64[s]").astype("int64"), f"amt_{k}": x.TX_AMOUNT.values, f"y_{k}": x.TX_FRAUD.values, f"id_{k}": x.TRANSACTION_ID.values, f"scen_{k}": x.SCEN.values})
    np.savez(f, episodes=ep, **S); print("fdh", seed, len(D), "rows", round(100*D.TX_FRAUD.mean(), 3), "% fraud", round(time.time()-t0), "s", flush=True)
