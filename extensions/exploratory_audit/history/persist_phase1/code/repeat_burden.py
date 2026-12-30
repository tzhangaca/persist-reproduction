"""Repeat-flag burden: of the wrong fraud flags in a window, how many land on a customer already wrongly flagged in that window?
For customers i in a group with k_i wrong flags:   repeat flags R = sum(max(k_i - 1, 0)) = (flags) - (customers flagged at least once).
The reference is the PERSIST reference: flags are reallocated at random inside each context stratum, flag counts per stratum fixed.
Exact expectations use hypergeometric probabilities; p values use Monte Carlo reallocation."""
import numpy as np
from numba import njit
from scipy.special import gammaln

def lchoose(a, b): return gammaln(a+1) - gammaln(b+1) - gammaln(a-b+1)

def topk_flags(score, ids):
    n = len(score); K = (n + 25)//50; o = np.lexsort((ids, -score)); f = np.zeros(n, np.int8); f[o[:K]] = 1; return f

def cells(ent, strat):
    """unique (entity, stratum) pairs with their number of opportunities"""
    key = ent.astype(np.int64)*(strat.max()+1) + strat; u, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    return u//(strat.max()+1), u % (strat.max()+1), n

def exact(ent, strat, flag, n_ent):
    """per-entity P(no flag), P(exactly one flag) and expected flags under within-stratum reallocation"""
    S = strat.max()+1; M = np.bincount(strat, minlength=S); F = np.bincount(strat, weights=flag, minlength=S).round().astype(int)
    e, s, n = cells(ent, strat); m, f = M[s], F[s]; ok = f <= m-n
    lq0 = np.where(ok, lchoose(m-n, np.minimum(f, m-n)) - lchoose(m, f), -np.inf)
    one = (f >= 1) & (f-1 <= m-n); q1 = np.where(one, n*np.exp(lchoose(m-n, np.clip(f-1, 0, m-n)) - lchoose(m, f)), 0.)
    q0 = np.exp(lq0); inf = q0 <= 0
    L = np.bincount(e, weights=np.where(inf, 0, lq0), minlength=n_ent); nz = np.bincount(e, weights=inf, minlength=n_ent)
    p0 = np.where(nz > 0, 0, np.exp(L)); r = np.bincount(e, weights=np.where(inf, 0, q1/np.where(inf, 1, q0)), minlength=n_ent)
    r1 = np.bincount(e, weights=np.where(inf, q1, 0), minlength=n_ent); p1 = np.where(nz == 0, p0*r, np.where(nz == 1, np.exp(L)*r1, 0))
    return p0, p1, np.bincount(e, weights=n*f/m, minlength=n_ent)

@njit(cache=True)
def _draws(ent, order, start, F, grp, n_ent, n_grp, B, seed, w, race):
    np.random.seed(seed); out = np.zeros((B, n_grp, 4)); buf = order.copy()
    for b in range(B):
        k = np.zeros(n_ent, np.int64)
        for s in range(len(F)):
            a, z = start[s], start[s+1]
            if F[s] == 0: continue
            if race:                                   # unequal weights: exponential races, smallest F_s win
                t = np.empty(z-a)
                for j in range(a, z): t[j-a] = -np.log(np.random.random())/w[ent[order[j]]]
                for j in np.argsort(t)[:F[s]]: k[ent[order[a+j]]] += 1
            else:                                      # equal weights: partial Fisher-Yates
                for j in range(F[s]):
                    r = a+j+int(np.random.random()*(z-a-j)); buf[a+j], buf[r] = buf[r], buf[a+j]; k[ent[buf[a+j]]] += 1
        for i in range(n_ent):
            if k[i] > 0:
                g = grp[i]
                for h in (g, n_grp-1):
                    if h < 0: continue
                    out[b, h, 0] += k[i]; out[b, h, 1] += 1; out[b, h, 2] += k[i] >= 2; out[b, h, 3] += k[i]*(k[i]-1)//2
    return out

def draws(ent, strat, flag, grp, n_grp, B=2000, seed=1, w=None):
    """B reallocations; columns: flags, customers flagged, customers flagged 2+, flag pairs; last group = everyone"""
    S = strat.max()+1; order = np.argsort(strat, kind="stable"); start = np.r_[0, np.cumsum(np.bincount(strat, minlength=S))]
    F = np.bincount(strat, weights=flag, minlength=S).round().astype(np.int64); n = len(grp)
    return _draws(ent.astype(np.int64), order, start, F, grp.astype(np.int64), n, n_grp, B, seed, np.ones(n) if w is None else w, w is not None)

def observed(ent, flag, grp, n_grp):
    k = np.bincount(ent, weights=flag, minlength=len(grp)).astype(int); o = np.zeros((n_grp, 4))
    for g in range(n_grp):
        m = np.ones(len(grp), bool) if g == n_grp-1 else grp == g; q = k[m]; o[g] = q.sum(), (q > 0).sum(), (q >= 2).sum(), (q*(q-1)//2).sum()
    return o, k
GROUPS = ("2-4", "5-19", "20+", "all")
def exposure_group(ent):
    n = np.bincount(ent); g = np.full(len(n), -1); g[(n >= 2) & (n <= 4)] = 0; g[(n >= 5) & (n <= 19)] = 1; g[n >= 20] = 2; return g, n
