"""Stage 21: RandomForest fresh-fit reproducibility DIAGNOSTIC (SYNTHETIC).

This test records findings; it does not assume a cause. It fails only if the
diagnostic itself is incomplete or internally inconsistent. The full record is
written to $STAGE21_DIAGNOSTIC_DIR/RF_REPRODUCIBILITY_DIAGNOSTIC.json when set.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import rf_reproducibility_diagnostic as diagnostic

VERDICTS = ('CONSISTENT_WITH_PARALLEL_N_JOBS_CAUSE', 'N_JOBS_NOT_SOLE_CAUSE',
            'NOT_REPRODUCED_IN_THIS_DIAGNOSTIC', 'UNEXPECTED_PATTERN')


@pytest.mark.time_limit(300)
def test_rf_fresh_fit_reproducibility_diagnostic(tmp_path):
    result = diagnostic.run(repeats=4)
    target = Path(os.environ.get('STAGE21_DIAGNOSTIC_DIR', tmp_path)) / 'RF_REPRODUCIBILITY_DIAGNOSTIC.json'
    target.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + '\n')
    assert result['seeds'] == [20260916, 101, 202, 303]
    assert len(result['records']) == 8
    for record in result['records']:
        assert len(record['comparisons_vs_repeat0']) == 3
        for comparison in record['comparisons_vs_repeat0']:
            for key in ('audit_scores', 'validation_scores', 'ordered_alert_sha_equal',
                        'membership_alert_sha_equal', 'raw_score_threshold_equal',
                        'validation_threshold_equal', 'persistence_statistics_equal'):
                assert key in comparison
            # Internal consistency: identical scores cannot yield different downstream values.
            if comparison['audit_scores']['bitwise_equal'] and comparison['validation_scores']['bitwise_equal']:
                assert comparison['ordered_alert_sha_equal'] and comparison['membership_alert_sha_equal']
                assert comparison['raw_score_threshold_equal'] and comparison['validation_threshold_equal']
                assert comparison['all_persistence_statistics_equal']
    assert result['cause_verdict'].startswith(VERDICTS)
    print('RF DIAGNOSTIC:', result['cause_verdict'], json.dumps(result['summary'], sort_keys=True))
