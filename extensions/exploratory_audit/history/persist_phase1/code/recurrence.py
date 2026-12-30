"""Recurrence ratio: is a legitimate customer who was wrongly flagged more likely than comparable customers to be wrongly flagged again?

For legitimate payments j of customer i in context stratum s (calendar day x 6-hour block x amount group [x channel]):
  p_s = K_s / M_s                      share of the stratum's legitimate payments that were flagged
  O_g = pairs of wrong flags on the same customer whose calendar days differ by g
  E_g = the number of such pairs expected if the K_s flags had fallen at random inside each stratum (exact, no simulation)
  ratio over a set of gaps = sum(O_g) / sum(E_g)
Strata never cross a calendar day, so for g >= 1 the two flags are independent under the reference and E_g is a sum of products p_s * p_t.
Counts over customers and days are held in dense arrays (customers x days)."""
import numpy as np


def day_tables(cust, day, strat, flag, n_cust=None):
    """per customer-day: wrong flags k, expected flags lam, and same-day pairs observed / expected"""
    n_cust = n_cust or cust.max() + 1; T = day.max() + 1; S = strat.max() + 1
    M = np.bincount(strat, minlength=S).astype(float); K = np.bincount(strat, weights=flag, minlength=S)
    p = np.divide(K, M, out=np.zeros(S), where=M > 0)
    cell = cust.astype(np.int64) * T + day; k = np.bincount(cell, weights=flag, minlength=n_cust * T).reshape(n_cust, T)
    lam = np.bincount(cell, weights=p[strat], minlength=n_cust * T).reshape(n_cust, T)
    key = cust.astype(np.int64) * S + strat; u, n = np.unique(key, return_counts=True); i, s = u // S, u % S; n = n.astype(float)
    both = np.divide(K * (K - 1), M * (M - 1), out=np.zeros(S), where=M > 1)
    sday = np.zeros(S, np.int64); sday[strat] = day
    c2 = i * T + sday[s]; sq = np.bincount(c2, weights=(n * p[s]) ** 2, minlength=n_cust * T).reshape(n_cust, T)
    same = np.bincount(c2, weights=n * (n - 1) / 2 * both[s], minlength=n_cust * T).reshape(n_cust, T)
    return k, lam, k * (k - 1) / 2, (lam ** 2 - sq) / 2 + same


def pairs(cust, day, strat, flag, gaps, n_cust=None):
    """observed and expected pairs per customer (rows) and gap band (columns); gaps = [(lo, hi), ...] in days, inclusive"""
    k, lam, o0, e0 = day_tables(cust, day, strat, flag, n_cust); T = k.shape[1]
    O = np.zeros((len(k), len(gaps))); E = np.zeros_like(O)
    for b, (lo, hi) in enumerate(gaps):
        for g in range(lo, min(hi, T - 1) + 1):
            if g == 0: O[:, b] += o0.sum(1); E[:, b] += e0.sum(1)
            else: O[:, b] += (k[:, :-g] * k[:, g:]).sum(1); E[:, b] += (lam[:, :-g] * lam[:, g:]).sum(1)
    return O, E


def ratio(O, E):
    """ratio of sums with a customer-clustered standard error on the log scale"""
    o, e = O.sum(0), E.sum(0); r = o / e; z = O - r * E; se = np.sqrt((z ** 2).sum(0)) / e; lse = np.divide(se, r, out=np.full_like(r, np.nan), where=r > 0)
    return r, r * np.exp(-1.96 * lse), r * np.exp(1.96 * lse), o, e
