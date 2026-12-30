"""Evaluate the new worlds by the rules in PROTOCOL_new_worlds.md. Usage: python 13_worlds_eval.py <worlds_dir> <out_dir>"""
import sys, os, glob, numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import recurrence as rr, repeat_burden as rb, common as cm
from sklearn.metrics import average_precision_score
W, O = sys.argv[1:3]; DAY = 86400; BANDS = [(0, 0), (1, 1), (2, 6), (7, 13), (14, 30), (7, 30)]; NM = ["d0", "d1", "d2_6", "d7_13", "d14_30", "d7_30"]
@njit(cache=True)
def rule(sc, y, cust, sec, o, nC, base, strict, delay, hold):
    """in time order: flag if score >= base; while a confirmed-good hold is active, only if score >= strict"""
    a = np.full(nC, -1, np.int64); b = np.full(nC, -1, np.int64); fl = np.zeros(len(y), np.int8); act = np.zeros(len(y), np.int8)
    for j in o:
        c = cust[j]; t = sec[j]; on = a[c] >= 0 and t >= a[c] and t < b[c]; act[j] = on
        if sc[j] >= (strict if on else base):
            fl[j] = 1
            if y[j] == 0 and not on: a[c] = t+delay; b[c] = t+delay+hold
    return fl, act
def meas(fl, y, cust, nC, amt):
    w = (fl == 1) & (y == 0); k = np.bincount(cust[w], minlength=nC); n = (y == 0).sum(); c = (fl == 1) & (y == 1)
    return dict(wrong_per_1000=1000*w.sum()/n, repeats_per_1000=1000*(k-(k > 0)).sum()/n, customers_flagged=(k > 0).sum(), customers_5plus=(k >= 5).sum(), fraud_caught_pct=100*c.sum()/max(y.sum(), 1), fraud_value_pct=100*amt[c].sum()/amt[y == 1].sum())
def tune(sc, y, cust, sec, o, nC, strict, hold, target, hi):
    lo = np.quantile(sc, .5)
    for _ in range(35):
        mid = (lo+hi)/2; n = ((rule(sc, y, cust, sec, o, nC, mid, strict, DAY, hold)[0] == 1) & (y == 0)).sum(); lo, hi = (lo, mid) if n < target else (mid, hi)
    return hi
R, P = [], []
for f in sorted(glob.glob(os.path.join(W, "*.npz"))):
    Z = np.load(f); tag, seed = os.path.basename(f)[:-4].split("_"); D = {}
    codes = np.unique(np.r_[Z["cust_va"], Z["cust_au"]]); nC = len(codes)
    for k in ("va", "au"):
        c = np.searchsorted(codes, Z[f"cust_{k}"]); D[k] = dict(c=c, t=Z[f"t_{k}"], amt=Z[f"amt_{k}"], y=Z[f"y_{k}"], id=Z[f"id_{k}"]); D[k]["o"] = np.lexsort((D[k]["id"], D[k]["t"]))
    a, v = D["au"], D["va"]; L = a["y"] == 0; day = (a["t"]//DAY)-(a["t"].min()//DAY); hour = (a["t"] % DAY)//3600; ex = Z["ctx_au"][L] if "ctx_au" in Z else None; n_i = np.bincount(a["c"][L], minlength=nC)
    comp = np.zeros(nC, bool)
    if tag == "fdh":
        t0 = (a["t"].min()//DAY-14)*DAY
        for k in ("va", "au"): m = (Z[f"scen_{k}"] == 3) & (D[k]["t"] >= t0); comp[D[k]["c"][m]] = True
    for inp in ("base", "customer"):
        sa, sv = Z[f"{inp}_au"].astype(float), Z[f"{inp}_va"].astype(float); c, d, h, am = a["c"][L], day[L], hour[L], a["amt"][L]; fl = cm.top(sa[L], a["id"][L], .02); row = dict(data=tag, seed=int(seed), inputs=inp, wrong_flags=int(fl.sum()), pr_auc=average_precision_score(a["y"], sa), fraud_caught_pct=100*((sa >= np.sort(sa[L])[::-1][int(fl.sum())-1]) & ~L).sum()/(~L).sum())
        k = np.bincount(c, weights=fl, minlength=nC); row.update(repeat_share_pct=100*(k-(k > 0)).sum()/fl.sum(), customers_flagged=int((k > 0).sum()), customers_5plus=int((k >= 5).sum()))
        for G in (5, 50):
            st = cm.strata(d, h, am, G, ex); Ob, E = rr.pairs(c, d, st, fl, BANDS, nC); r, lo, hi, _, _ = rr.ratio(Ob, E); row.update({f"rr{G}_{n}": x for n, x in zip(NM, r)}); row[f"rr{G}_lo"], row[f"rr{G}_hi"] = lo[-1], hi[-1]
            if G == 5:
                p0, p1, mu = rb.exact(c, st, fl, nC); row["repeat_OE"] = (k-(k > 0)).sum()/(mu.sum()-(1-p0).sum()); big = n_i >= 20; row["two_flag_excess_20plus_pp"] = 100*((k[big] >= 2).mean()-(1-p0-p1)[big].mean()); row["rr5_20plus"] = rr.ratio(Ob[big], E[big])[0][-1]
                g5 = (n_i >= 5) & (n_i <= 19); row["two_flag_excess_5_19_pp"] = 100*((k[g5] >= 2).mean()-(1-p0-p1)[g5].mean())
                if tag == "fdh": row.update(rr5_nofraud=rr.ratio(Ob[~comp], E[~comp])[0][-1], rr5_fraud=rr.ratio(Ob[comp], E[comp])[0][-1], fraud_customers=int((comp & (n_i > 0)).sum()), fraud_customers_pay_pct=100*comp[c].mean(), fraud_customers_flag_pct=100*k[comp].sum()/k.sum())
        R.append(row)
        # policies: every threshold is set in the validation month and then left alone
        vl = np.sort(sv[v["y"] == 0])[::-1]; K = int(round(.02*len(vl))); base = vl[K-1]; strict = vl[int(round(.005*len(vl)))-1]; none, _ = rule(sa, a["y"], a["c"], a["t"], a["o"], nC, base, np.inf, DAY, 0); m0 = meas(none, a["y"], a["c"], nC, a["amt"]); P.append(dict(data=tag, seed=int(seed), inputs=inp, rule="none", **m0))
        for name, st_, hold in (("30 days, top 0.5% still flagged", strict, 30), ("7 days, top 0.5% still flagged", strict, 7), ("30 days, never flagged", np.inf, 30)):
            b1 = tune(sv, v["y"], v["c"], v["t"], v["o"], nC, st_, hold*DAY, K, base); fl1, _ = rule(sa, a["y"], a["c"], a["t"], a["o"], nC, b1, st_, DAY, hold*DAY); P.append(dict(data=tag, seed=int(seed), inputs=inp, rule=name, **meas(fl1, a["y"], a["c"], nC, a["amt"])))
        # why the rule helps or hurts: precision of flags that the rule removes against precision of the flags it buys elsewhere (audit month, same number of wrong flags)
        tgt = ((none == 1) & L).sum(); lo_, b2 = 0, tune(sa, a["y"], a["c"], a["t"], a["o"], nC, strict, 30*DAY, tgt, base); fl2, act = rule(sa, a["y"], a["c"], a["t"], a["o"], nC, b2, strict, DAY, 30*DAY); gone, new = (none == 1) & (fl2 == 0), (none == 0) & (fl2 == 1)
        P[-3].update(removed_flags=int(gone.sum()), removed_precision=100*a["y"][gone].mean(), added_flags=int(new.sum()), added_precision=100*a["y"][new].mean(), fraud_change_same_wrong_pp=100*(((fl2 == 1) & ~L).sum()-((none == 1) & ~L).sum())/(~L).sum())
    print(tag, seed, flush=True)
R, P = pd.DataFrame(R), pd.DataFrame(P); R.to_csv(os.path.join(O, "worlds_measure.csv"), index=False); P.to_csv(os.path.join(O, "worlds_policy.csv"), index=False)
