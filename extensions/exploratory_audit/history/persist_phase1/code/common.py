import os, numpy as np, pandas as pd
def load(S):
    A = pd.read_csv(os.path.join(S, "audit_events.csv.gz")); A["t"] = pd.to_datetime(A.TX_DATETIME); L = (A.TX_FRAUD == 0).values; B = A[L]
    d = B.t.dt.normalize(); day = ((d - d.min()).dt.days).values; cust = pd.factorize(B.CUSTOMER_ID, sort=True)[0]; hour = B.t.dt.hour.values
    return A, L, B, cust, day, hour, B.TX_AMOUNT.values, B.TRANSACTION_ID.values, pd.factorize(B.stratum, sort=True)[0]
def strata(day, hour, amt, G, extra=None, h=6):
    a = np.searchsorted(np.quantile(amt, np.arange(1, G)/G), amt, side="right"); s = (day.astype(np.int64)*(24//h) + hour//h)*G + a
    if extra is not None: s = s*(extra.max()+1) + extra
    return np.unique(s, return_inverse=True)[1]
def top(score, ids, share):
    K = int(round(share*len(score))); f = np.zeros(len(score)); f[np.lexsort((ids, -score))[:K]] = 1; return f
def two_flag(cust, strat, flag, rb):
    n = cust.max()+1; p0, p1, mu = rb.exact(cust, strat, flag, n); k = np.bincount(cust, weights=flag, minlength=n)
    return (k >= 2).sum()/max((1-p0-p1).sum(), 1e-9), (k-(k > 0)).sum()/max(flag.sum()-(1-p0).sum(), 1e-9)
