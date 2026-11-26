#!/usr/bin/env python3
"""Stage 21 RandomForest fresh-fit reproducibility DIAGNOSTIC (SYNTHETIC only, PRIVATE).

Question: do repeated fresh fits of the SAME frozen RandomForest spec on the
SAME data reproduce bitwise, and if not, how far do differences propagate?

For each frozen RF seed, the frozen ``fit_binary_model`` + ``evaluate_model_scores``
are called ``repeats`` times, unchanged, and every repeat is compared with
repeat 0 on:
  * raw audit / validation prediction differences (count, max |d|, max ULP);
  * ordered alert SHA and membership-only alert SHA (and the frozen alert_set_sha256);
  * operating-point thresholds (raw_score_threshold, validation_frozen_threshold);
  * final persistence statistics (primary RQ1 and every sensitivity population).

Cause test (NOT assumed): the same is repeated with a DIAGNOSTIC-ONLY variant
``n_jobs=1``. That variant is never used for any paper result and the frozen
parameters are not modified. The verdict is descriptive, not proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from import_identity import import_frozen_package  # noqa: E402

import_frozen_package(ROOT / 'frozen_repo', ROOT / 'manifests' / 'pinned_frozen_git_manifest.json')

from fp_persistence.config import load_manifest  # noqa: E402
from fp_persistence.confirmation import (ExecutionControls, evaluate_model_scores,  # noqa: E402
                                         resolve_fields)
from fp_persistence.features import ELIGIBLE_FEATURES  # noqa: E402
from fp_persistence.model_registry import ModelRunSpec, build_rq1_model_registry, fit_binary_model  # noqa: E402
from fp_persistence.temporal import make_temporal_split  # noqa: E402

from resumable_fdh_runner import alert_digests  # noqa: E402
from stage21_synthetic_fixture import synthetic_frame  # noqa: E402

ENVIRONMENT = 'fraud_detection_handbook'
STAT_FIELDS = ('observed_repeat_fp_proportion', 'null_expected_repeat_fp_proportion',
               'excess_repeat_fp_percentage_points', 'eligible_entity_count', 'repeated_fp_entity_count')


def _prepare(permutations: int):
    manifest = load_manifest(ROOT / 'frozen_repo/configs/implementation_manifest.yaml')
    frame = synthetic_frame()
    fields = resolve_fields(ENVIRONMENT, manifest)
    split = make_temporal_split(frame[fields.timestamp], audit_days=manifest['temporal_design']['audit_days'],
                                validation_days=manifest['temporal_design']['validation_days'])
    training, validation, audit = (frame.loc[split.training].copy(), frame.loc[split.validation].copy(),
                                   frame.loc[split.audit].copy())
    policy = ELIGIBLE_FEATURES[ENVIRONMENT]
    controls = ExecutionControls(permutations, 2026091601, 2, 2026091602, synthetic_fixture=True)
    return manifest, fields, training, validation, audit, policy, controls


def _one_fit(spec, prepared) -> dict[str, Any]:
    manifest, fields, training, validation, audit, policy, controls = prepared
    fitted = fit_binary_model(spec, training, training[fields.label], validation, validation[fields.label],
                              numeric_features=policy['numeric'], categorical_features=policy['categorical'])
    audit_scores = np.asarray(fitted.predict_scores(audit), dtype=np.float64)
    validation_scores = np.asarray(fitted.predict_scores(validation), dtype=np.float64)
    output, _, alerts = evaluate_model_scores(
        environment=ENVIRONMENT, audit=audit, validation=validation, audit_scores=audit_scores,
        validation_scores=validation_scores, training=training, fields=fields, manifest=manifest,
        controls=controls)
    populations = {'primary_rq1': output['primary_rq1'], **output['sensitivities']}
    return {'audit_scores': audit_scores, 'validation_scores': validation_scores,
            'alerts': alert_digests(alerts), 'frozen_alert_set_sha256': output['alert_set_sha256'],
            'raw_score_threshold': output['score_tail_diagnostics']['raw_score_threshold'],
            'validation_threshold': output['sensitivities']['validation_frozen_threshold']['validation_threshold'],
            'stats': {name: {f: pop.get(f) for f in STAT_FIELDS} for name, pop in populations.items()}}


def _score_delta(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    differ = a.view(np.uint64) != b.view(np.uint64)
    if not differ.any():
        return {'n_differ': 0, 'max_abs': 0.0, 'max_ulp': 0.0, 'bitwise_equal': True}
    d = np.abs(a - b)
    ulp = d / np.spacing(np.maximum(np.abs(a), np.abs(b)))
    return {'n_differ': int(differ.sum()), 'max_abs': float(d.max()), 'max_ulp': float(ulp.max()),
            'bitwise_equal': False}


def _same(x: Any, y: Any) -> bool:
    if isinstance(x, float) or isinstance(y, float):
        return x is not None and y is not None and float(x).hex() == float(y).hex()
    return x == y


def _compare(base: dict, other: dict) -> dict[str, Any]:
    stats = {}
    for population, values in base['stats'].items():
        stats[population] = {f: _same(values[f], other['stats'][population][f]) for f in STAT_FIELDS}
    return {
        'audit_scores': _score_delta(base['audit_scores'], other['audit_scores']),
        'validation_scores': _score_delta(base['validation_scores'], other['validation_scores']),
        'ordered_alert_sha_equal': base['alerts']['ordered_alert_sha256'] == other['alerts']['ordered_alert_sha256'],
        'membership_alert_sha_equal': base['alerts']['membership_alert_sha256'] == other['alerts']['membership_alert_sha256'],
        'frozen_alert_set_sha_equal': base['frozen_alert_set_sha256'] == other['frozen_alert_set_sha256'],
        'raw_score_threshold_equal': _same(base['raw_score_threshold'], other['raw_score_threshold']),
        'validation_threshold_equal': _same(base['validation_threshold'], other['validation_threshold']),
        'persistence_statistics_equal': stats,
        'all_persistence_statistics_equal': all(all(v.values()) for v in stats.values()),
    }


def run(repeats: int = 4, permutations: int = 25) -> dict[str, Any]:
    t0 = time.perf_counter()
    prepared = _prepare(permutations)
    specs = [s for s in build_rq1_model_registry() if s.family == 'RandomForest']
    variants = {'frozen_parameters_n_jobs_-1': None, 'DIAGNOSTIC_ONLY_n_jobs_1': 1}
    records = []
    for spec in specs:
        if spec.parameters.get('n_jobs') != -1:
            raise RuntimeError('Unexpected frozen RF parameters; diagnostic premise changed')
        for variant, n_jobs in variants.items():
            run_spec = spec if n_jobs is None else ModelRunSpec(spec.family, spec.configuration, spec.seed,
                                                                dict(spec.parameters, n_jobs=n_jobs))
            fits = [_one_fit(run_spec, prepared) for _ in range(repeats)]
            comparisons = [_compare(fits[0], f) for f in fits[1:]]
            records.append({
                'seed': spec.seed, 'variant': variant, 'repeats': repeats, 'comparisons_vs_repeat0': comparisons,
                'any_score_difference': any(not c['audit_scores']['bitwise_equal'] or not c['validation_scores']['bitwise_equal']
                                            for c in comparisons),
                'any_threshold_difference': any(not (c['raw_score_threshold_equal'] and c['validation_threshold_equal'])
                                                for c in comparisons),
                'any_ordered_alert_change': any(not c['ordered_alert_sha_equal'] for c in comparisons),
                'any_alert_membership_change': any(not c['membership_alert_sha_equal'] for c in comparisons),
                'any_persistence_statistic_change': any(not c['all_persistence_statistics_equal'] for c in comparisons),
                'max_audit_score_ulp': max(c['audit_scores']['max_ulp'] for c in comparisons),
            })
    by_variant = {v: [r for r in records if r['variant'] == v] for v in variants}
    frozen_diff = any(r['any_score_difference'] for r in by_variant['frozen_parameters_n_jobs_-1'])
    single_diff = any(r['any_score_difference'] for r in by_variant['DIAGNOSTIC_ONLY_n_jobs_1'])
    if frozen_diff and not single_diff:
        verdict = 'CONSISTENT_WITH_PARALLEL_N_JOBS_CAUSE (descriptive; not proof)'
    elif frozen_diff and single_diff:
        verdict = 'N_JOBS_NOT_SOLE_CAUSE (differences also with n_jobs=1)'
    elif not frozen_diff and not single_diff:
        verdict = 'NOT_REPRODUCED_IN_THIS_DIAGNOSTIC (no score differences observed)'
    else:
        verdict = 'UNEXPECTED_PATTERN (differences only with n_jobs=1)'
    summary = {}
    for variant, rows in by_variant.items():
        summary[variant] = {key: any(r[key] for r in rows) for key in (
            'any_score_difference', 'any_threshold_difference', 'any_ordered_alert_change',
            'any_alert_membership_change', 'any_persistence_statistic_change')}
        summary[variant]['max_audit_score_ulp'] = max(r['max_audit_score_ulp'] for r in rows)
    return {'schema': 'stage21-rf-reproducibility-diagnostic-v1',
            'scope': 'SYNTHETIC FIXTURE ONLY; DIAGNOSTIC; n_jobs=1 variant is not a frozen parameter',
            'cpu_count': os.cpu_count(), 'thread_environment': {k: os.environ.get(k) for k in (
                'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
            'repeats_per_variant': repeats, 'permutation_replicates': permutations,
            'seeds': [s.seed for s in specs], 'summary': summary, 'cause_verdict': verdict,
            'records': records, 'elapsed_seconds': round(time.perf_counter() - t0, 3)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    result = run(a.repeats)
    text = json.dumps(result, indent=2, sort_keys=True, default=str) + '\n'
    if a.out:
        if a.out.exists():
            raise SystemExit(f'refusing to overwrite {a.out}')
        a.out.write_text(text)
    print(json.dumps({'cause_verdict': result['cause_verdict'], 'summary': result['summary'],
                      'sha256': hashlib.sha256(text.encode()).hexdigest()}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
