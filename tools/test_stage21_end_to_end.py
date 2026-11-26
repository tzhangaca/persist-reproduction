"""Stage 21: CONDITIONAL-ON-IDENTICAL-SCORES parity, frozen vs accelerated (SYNTHETIC).

Scope label: CONDITIONAL_ON_IDENTICAL_SCORES_PARITY.
Both sessions replay the SAME saved model score vectors (from one fresh-fit
frozen session), so model fitting is excluded from the comparison. Any
difference can only come from the RQ1/RQ2 computation. Acceptance is EXACT
(bitwise) equality of the complete 28-model / 30-pair output.
This is NOT fresh-model reproducibility; see test_stage21_rf_diagnostic.py.
"""
from __future__ import annotations

import pytest

from conftest import E2E_BOOTSTRAPS, E2E_PERMUTATIONS, deep_differences

SCOPE = 'CONDITIONAL_ON_IDENTICAL_SCORES_PARITY'


def _same_saved_scores(a, b):
    """Prove both sessions consumed byte-identical score vectors for all 28 models."""
    keys = sorted(p.stem for p in a['session'].score_dir.glob('*.json'))
    assert len(keys) == 28
    for key in keys:
        meta_a, arrays_a = a['session'].load_scores(key)
        meta_b, arrays_b = b['session'].load_scores(key)
        assert meta_a == meta_b, key
        for x, y in zip(arrays_a, arrays_b):
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), key


@pytest.mark.time_limit(300)
def test_conditional_on_identical_scores_parity_frozen_vs_accelerated(frozen_replayed_run,
                                                                      accelerated_replayed_run):
    assert frozen_replayed_run['scores'] == accelerated_replayed_run['scores']
    assert frozen_replayed_run['scores'].startswith('replayed_from:')
    _same_saved_scores(frozen_replayed_run, accelerated_replayed_run)
    results = frozen_replayed_run['results']
    assert len(results['fitted_model_runs']) == 28 and results['rq2']['pair_count'] == 30
    assert results['execution_controls']['permutation_replicates'] == E2E_PERMUTATIONS
    assert results['execution_controls']['bootstrap_replicates'] == E2E_BOOTSTRAPS
    diffs = deep_differences(results, accelerated_replayed_run['results'])
    assert diffs == [], (SCOPE, diffs)


@pytest.mark.time_limit(300)
def test_score_replay_reproduces_the_fresh_fit_session_exactly(frozen_run, frozen_replayed_run):
    """Sanity check of the replay mechanism itself (same scores -> same output)."""
    _same_saved_scores(frozen_run, frozen_replayed_run)
    assert deep_differences(frozen_run['results'], frozen_replayed_run['results']) == []


@pytest.mark.time_limit(120)
def test_conditional_parity_draw_payloads_identical(frozen_replayed_run, accelerated_replayed_run):
    pairs = sorted(p.stem for p in frozen_replayed_run['session'].pair_dir.glob('*.json'))
    assert len(pairs) == 30
    assert pairs == sorted(p.stem for p in accelerated_replayed_run['session'].pair_dir.glob('*.json'))
    for pair in pairs:
        f_payload, _ = frozen_replayed_run['session'].load_pair(pair)
        a_payload, _ = accelerated_replayed_run['session'].load_pair(pair)
        for field in ('estimate', 'interval', 'differences_hex_sha256', 'positions_sha256',
                      'entities_sha256', 'draws_identity_sha256'):
            assert f_payload[field] == a_payload[field], (SCOPE, pair, field)
        assert f_payload['kernel_mode'] == 'frozen' and a_payload['kernel_mode'] == 'accelerated'


@pytest.mark.time_limit(60)
def test_rq1_references_estimable_in_fixture(frozen_run):
    """Guard against a vacuous comparison: the fixture must exercise RQ1 references."""
    runs = frozen_run['results']['rq1_cross_family']['runs']
    estimable = [r for r in runs if r['primary_rq1'].get('null_expected_repeat_fp_proportion') is not None]
    assert estimable, 'no estimable primary RQ1 population in synthetic fixture'
