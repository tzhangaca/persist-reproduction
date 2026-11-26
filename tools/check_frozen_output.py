#!/usr/bin/env python3
"""Read-only checkpoint/final-output inspection against THREE sentinel reconstructions.

NO raw FDH data is loaded; local PRIVATE results are inspected in place.
Three sentinel checks are NOT a full 28-run paper provenance validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

EVIDENCE = {
    'LogisticRegression': 'shareable_LR101_reproduction_summary.json',
    'RandomForest': 'shareable_RF101_reproduction_summary.json',
    'LGBM-Base': 'shareable_LGBM101_reproduction_summary.json',
}


def compare(folder: Path) -> dict:
    results = folder / 'PRIVATE_frozen_results.json'
    if not results.exists():
        return {'status': 'NO_COMPLETE_FROZEN_RESULTS',
                'explanation': 'Stage6 did not emit intermediate results. Existing Stage7 checkpoint status is inspected separately.'}
    o = json.loads(results.read_text(encoding='utf-8'))
    r1 = o['rq1_cross_family']['runs']
    status = {'status': 'CHECKING_COMPLETED_FROZEN_RESULT',
              'rq1_run_count': len(r1),
              'rq2_pair_count': o['rq2']['pair_count'],
              'rq3_run_count': len(o['rq3']['runs']),
              'fitted_run_count': len(o['fitted_model_runs']),
              'sentinel_checks': {},
              'note': 'The reference is POST_CONFIRMATORY reconstruction, NOT earliest September original.'}
    all_pass = all([len(r1) == 12, o['rq2']['pair_count'] == 30,
                    len(o['rq3']['runs']) == 8, len(o['fitted_model_runs']) == 28])
    for family, source in EVIDENCE.items():
        rows = [x for x in r1 if x['family'] == family and x['seed'] == 101]
        if len(rows) != 1:
            status['sentinel_checks'][family] = {'error': 'missing or duplicate seed101'}
            all_pass = False
            continue
        run = rows[0]
        ref = json.loads((Path(__file__).resolve().parents[1] / 'evidence' / source).read_text())
        comparisons = ref['comparison']
        metrics = {
            'roc_auc': run['metrics']['roc_auc'],
            'pr_auc': run['metrics']['pr_auc'],
            'primary_eligible_entities': run['primary_rq1']['eligible_entity_count'],
            'primary_repeated_entities': run['primary_rq1']['repeated_fp_entity_count'],
            'primary_excess_pp': run['primary_rq1']['excess_repeat_fp_percentage_points'],
            'budget_k': run['exact_budget']['k'],
        }
        checks = {k: {'pass': abs(float(v) - float(comparisons[k]['reconstruction'])) <= 1e-8,
                      'difference': float(v) - float(comparisons[k]['reconstruction'])}
                  for k, v in metrics.items()}
        all_pass = all(x['pass'] for x in checks.values()) and all_pass
        observed_hash = run['alert_set_sha256']
        status['sentinel_checks'][family] = {
            'numeric_checks': checks,
            'ordered_event_sha256': observed_hash,
            'ordered_hash_matches_reconstruction': observed_hash == comparisons['selected_alert_hash']['reconstruction'],
            'ordered_hash_matches_previous_fresh_rerun': observed_hash == comparisons['selected_alert_hash']['rerun'],
            'ordered_event_hash_interpretation': 'Order-sensitive hashes are not event-membership verification; RF-101 has a documented 7-position order difference.',
        }
    status['status'] = ('THREE_SENTINEL_NUMERIC_CHECKS_PASS_NOT_FULL_PAPER_VERIFICATION'
                        if all_pass else 'CHECK_FAILED_OR_INCOMPLETE')
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--private-output', type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(compare(a.private_output.expanduser()), indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
