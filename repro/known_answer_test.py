#!/usr/bin/env python3
"""Smoke-level known-answer test of the FROZEN research statistic (synthetic; < 1 minute).

Uses the unmodified frozen modules (persistence, null_reference, diagnostics) on a 14-event
fixture whose conditional reference can be enumerated exactly:
  1. observed persistence equals the hand count;
  2. the exact reference mean from full enumeration of every within-stratum allocation equals the
     hypergeometric formula (manuscript Eq. for q0, q1) exactly (rational arithmetic);
  3. the frozen Monte Carlo reference (20,000 draws) is within 5 Monte Carlo standard errors of
     the exact mean, and every Monte Carlo value lies in the enumerated support;
  4. frozen alert-set Jaccard / churn give the hand-computed values.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from math import comb, sqrt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from import_identity import import_frozen_package  # noqa: E402

import_frozen_package(ROOT / 'frozen_repo', ROOT / 'manifests' / 'pinned_frozen_git_manifest.json')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fp_persistence.diagnostics import compute_alert_churn, compute_alert_set_overlap  # noqa: E402
from fp_persistence.null_reference import simulate_context_reference  # noqa: E402
from fp_persistence.persistence import compute_persistence_summary, compute_repeat_fp_by_entity  # noqa: E402

ENT = list('AAABBBCCCDDDEE')
STR = ['s1', 's1', 's2', 's1', 's2', 's2', 's1', 's2', 's3', 's3', 's1', 's2', 's3', 's1']
FP = [1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0]
EXPOSURE = (3, 3)  # A-D eligible (3 events each); E ineligible (2 events)
frame = pd.DataFrame({'entity': ENT, 'stratum': STR, 'legit': True, 'fp': FP})


def statistic(df: pd.DataFrame) -> float:
    ent = compute_repeat_fp_by_entity(df, entity_column='entity', legitimate_column='legit',
                                      false_positive_column='fp', exposure_min=EXPOSURE[0], exposure_max=EXPOSURE[1])
    return compute_persistence_summary(ent).proportion


def enumerate_reference():
    groups = [(list(g.index), int(g['fp'].sum())) for _, g in frame.groupby('stratum')]
    eligible = [e for e, n in Counter(ENT).items() if EXPOSURE[0] <= n <= EXPOSURE[1]]
    dist = Counter()
    for combo in product(*[combinations(idx, k) for idx, k in groups]):
        flagged = Counter(ENT[i] for c in combo for i in c)
        dist[Fraction(sum(flagged[e] >= 2 for e in eligible), len(eligible))] += 1
    total = sum(dist.values())
    return sum(v * c for v, c in dist.items()) / total, set(dist), total


def analytic_reference():
    eligible = [e for e, n in Counter(ENT).items() if EXPOSURE[0] <= n <= EXPOSURE[1]]
    M = Counter(STR)
    K = Counter(s for s, f in zip(STR, FP) if f)
    acc = Fraction(0)
    for e in eligible:
        n = Counter(s for s, x in zip(STR, ENT) if x == e)
        p0, p1 = Fraction(1), Fraction(0)
        for s, nis in n.items():
            q0 = Fraction(comb(M[s] - nis, K[s]), comb(M[s], K[s]))
            q1 = Fraction(nis * comb(M[s] - nis, K[s] - 1), comb(M[s], K[s])) if K[s] >= 1 else Fraction(0)
            p0, p1 = p0 * q0, p1 * q0 + p0 * q1
        acc += 1 - p0 - p1
    return acc / len(eligible)


observed = statistic(frame)
exact, support, n_alloc = enumerate_reference()
analytic = analytic_reference()
B = 20000
ref = simulate_context_reference(frame, stratum_column='stratum', false_positive_column='fp',
                                 statistic=statistic, replicates=B, rng_seed=2026091601)
values = np.asarray(ref.replicates)
mcse = values.std(ddof=1) / sqrt(B)
checks = {
    'observed_equals_hand_count_0.5': observed == 0.5,            # A and C have >=2 flags among A-D
    'enumeration_equals_analytic_exactly': exact == analytic,
    'frozen_mc_within_5_mcse': abs(ref.expectation - float(exact)) <= 5 * mcse,
    'frozen_mc_values_in_enumerated_support': set(Fraction(v).limit_denominator(4) for v in values) <= support,
    'frozen_jaccard_2_over_6': compute_alert_set_overlap({1, 2, 3, 4}, {3, 4, 5, 6}) == 2 / 6,
    'frozen_churn_0.5': compute_alert_churn({1, 2, 3, 4}, {3, 4, 5, 6}) == 0.5,
}
checks = {k: bool(v) for k, v in checks.items()}
report = {'status': 'KNOWN_ANSWER_PASS' if all(checks.values()) else 'KNOWN_ANSWER_FAIL', 'checks': checks,
          'observed': observed, 'exact_reference_mean': f'{exact.numerator}/{exact.denominator}',
          'exact_reference_mean_float': float(exact), 'enumerated_allocations': n_alloc,
          'frozen_mc_mean': float(ref.expectation), 'frozen_mc_replicates': B, 'mcse': float(mcse)}
print(json.dumps(report, indent=2))
sys.exit(0 if all(checks.values()) else 1)
