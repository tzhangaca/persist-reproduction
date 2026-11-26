#!/usr/bin/env python3
"""Stage 21 four-track RQ2 report (PRIVATE). Runs AFTER a runner session.

Four separately labelled tracks, each with its own directory and provenance.
Labels and status values are closed enums; no track falls back to another.

1. LEGACY_OBSERVED_REPLAY            COMPUTED_THIS_RUN
   Frozen statistic 100*(observed_L - observed_R), verbatim from the run, plus
   references to the complete saved draws (differences + position matrix).
2. CORRECTED_FIXED_REFERENCE_EXCESS  COMPUTED_THIS_RUN_POST_OUTCOME
   Vendored, SHA-pinned ``rq2_correction.py`` from commit 6414f55
   (``build_correction_payload``: interval translation by 100*(E_R - E_L) with
   the same run's fixed reference means). Additionally recomputed per draw
   (d_b + shift, then the percentile interval) from the saved differences and
   compared with the translated interval (ULP distance + margin agreement).
   Post-outcome label retained. Does NOT propagate reference uncertainty.
3. ANALYTIC_FIXED_REFERENCE_SENSITIVITY  NOT_COMPUTED_NO_SAVED_HISTORICAL_ARTIFACT
   Placeholder only (no saved historical artifact exists; Stage 20).
4. REESTIMATED_REFERENCE_SENSITIVITY  HISTORICAL_AGGREGATE_ONLY; ARRAYS_NOT_VERIFIED
   NOT recomputed (expensive; separate approval required). Records the
   historical engine SHA and the 30-pair CSV SHA/counts only. The historical
   per-draw arrays are not available here and are NOT marked verified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
FROZEN = ROOT / 'frozen_repo'
PINNED_MANIFEST = ROOT / 'manifests' / 'pinned_frozen_git_manifest.json'
VENDOR_PATH = ROOT / 'vendor' / 'rq2_correction_6414f55.py'
VENDOR_SHA256 = 'fe171b87fb695f27e7ff399071cce4d79ff52541f480dd5b2e5fd6ebfcc3e023'
VENDOR_COMMIT = '6414f55ba5bd6526679adcc1b57c0572afb452d5'
VENDOR_MODULE = 'fp_persistence.rq2_correction_6414f55'
HISTORICAL_CSV = ROOT / 'aggregate_results' / 'FDH_RQ2_Postconfirmatory_Reestimated_Reference.csv'
HISTORICAL_CSV_SHA256 = '3da074b4d9944a026ced74c0b9a5b300fb6855e6ff595236fd2ca2105e6e5df7'
HISTORICAL_ENGINE_SHA256 = '3dbf4bc8d42d772381870c9e2eb0486090d06c7e8f8c8cd3db10fbaeb17ef247'
STAGE20_ZIP_NAME = 'Persistence_Stage20_Claude_Architecture_Adjudication_PRIVATE_2026-11-04.zip'
STAGE20_ZIP_SHA256 = 'cc51dddf65b85c30fe42bffd0d23e3bc8910f88a9e8f6de1e5473ec99c809d26'
MARGINS = ('0.5', '0.75', '0.82', '1.0')

TRACK_STATUS = {
    'LEGACY_OBSERVED_REPLAY': 'COMPUTED_THIS_RUN',
    'CORRECTED_FIXED_REFERENCE_EXCESS': 'COMPUTED_THIS_RUN_POST_OUTCOME',
    'ANALYTIC_FIXED_REFERENCE_SENSITIVITY': 'NOT_COMPUTED_NO_SAVED_HISTORICAL_ARTIFACT',
    'REESTIMATED_REFERENCE_SENSITIVITY': 'HISTORICAL_AGGREGATE_ONLY; ARRAYS_NOT_VERIFIED',
}
_FORBIDDEN_VERIFIED = re.compile(r'(?<!NOT_)VERIFIED')

sys.path.insert(0, str(TOOLS))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_track_record(record: dict[str, Any]) -> None:
    label, status = record.get('track_label'), record.get('status')
    if label not in TRACK_STATUS:
        raise ValueError(f'Unknown RQ2 track label {label!r}')
    if status != TRACK_STATUS[label]:
        raise ValueError(f'Track {label} has non-permitted status {status!r}')
    for text in json.dumps(record, default=str).split('"'):
        if _FORBIDDEN_VERIFIED.search(text):
            raise ValueError(f'Track {label} contains a positive VERIFIED claim: {text!r}')


def load_vendored_correction():
    from import_identity import import_frozen_package, verify_loaded_frozen_modules
    import_frozen_package(FROZEN, PINNED_MANIFEST)
    actual = sha256_file(VENDOR_PATH)
    if actual != VENDOR_SHA256:
        raise RuntimeError(f'Vendored rq2_correction SHA mismatch: {actual}')
    if VENDOR_MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(VENDOR_MODULE, VENDOR_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[VENDOR_MODULE] = module
        spec.loader.exec_module(module)
    verify_loaded_frozen_modules(FROZEN, PINNED_MANIFEST,
                                 allow_vendored={VENDOR_MODULE: (VENDOR_PATH, VENDOR_SHA256)})
    return sys.modules[VENDOR_MODULE]


def pair_name(comparison: dict[str, Any]) -> str:
    left, right = comparison['left'], comparison['right']
    return f"{left['configuration']}__{int(left['seed'])}__VS__{right['configuration']}__{int(right['seed'])}"


def ulp_distance(a: float, b: float) -> float | None:
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    if a == b:
        return 0.0
    return abs(a - b) / float(np.spacing(max(abs(a), abs(b))))


def strict_equivalent(low: float, high: float, margin: float) -> bool:
    return low > -margin and high < margin


def historical_counts() -> dict[str, Any]:
    actual = sha256_file(HISTORICAL_CSV)
    if actual != HISTORICAL_CSV_SHA256:
        raise RuntimeError(f'Historical RQ2 CSV SHA mismatch: {actual}')
    with HISTORICAL_CSV.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    counts = {}
    for suffix in ('0_50', '0_75', '0_82', '1_00'):
        counts[suffix] = {
            'historical_corrected': sum(r[f'historical_equivalent_margin_{suffix}'] == 'True' for r in rows),
            'reestimated_reference': sum(r[f'new_equivalent_margin_{suffix}'] == 'True' for r in rows),
        }
    return {'rows': len(rows), 'counts': counts, 'csv_sha256': actual}


def build_four_tracks(run_folder: Path, results_path: Path, out_dir: Path) -> dict[str, Any]:
    from resumable_fdh_runner import CheckpointSession, checked_json
    run_folder = Path(run_folder).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise SystemExit(f'refusing to overwrite {out_dir}')
    correction = load_vendored_correction()
    from fp_persistence.config import load_manifest
    identity = checked_json(run_folder / 'RUN_IDENTITY.json')
    synthetic = identity['data_sha256'] == 'SYNTHETIC_TEST_ONLY'
    session = CheckpointSession(run_folder, identity, kernel_mode=identity['kernel_mode'])
    results = json.loads(Path(results_path).read_text(encoding='utf-8'))
    manifest = load_manifest(FROZEN / 'configs/implementation_manifest.yaml')
    common = {'run_folder': str(run_folder), 'results_sha256': sha256_file(results_path),
              'run_identity_sha256': session.identity_sha, 'kernel_mode': identity['kernel_mode'],
              'data_sha256': identity['data_sha256'], 'synthetic_fixture': synthetic,
              'report_tool_sha256': sha256_file(Path(__file__))}

    # ---- Track 1: legacy observed replay (+ complete draw references)
    legacy_rows = []
    for index, comparison in enumerate(results['rq2']['comparisons'], start=1):
        row = {'comparison_index': index, 'pair': pair_name(comparison),
               'legacy': comparison}
        loaded = session.load_pair(pair_name(comparison)) if comparison.get('status') != 'NOT_ESTIMABLE' else None
        if loaded is not None:
            payload, differences = loaded
            same_interval = [float(x).hex() for x in payload['interval']] == \
                            [float(x).hex() for x in comparison['unadjusted_90_percent_ci']]
            same_estimate = float(payload['estimate']).hex() == float(comparison['paired_difference_percentage_points']).hex()
            if not (same_interval and same_estimate):
                raise RuntimeError(f'Results and checkpoint disagree for {row["pair"]}')
            row['complete_draws'] = {k: payload[k] for k in (
                'draw_count', 'differences_npz_sha256', 'differences_hex_sha256', 'draws_ref',
                'draws_matrix_shared', 'entities_sha256', 'positions_sha256', 'draws_identity_sha256')}
        legacy_rows.append(row)
    tracks: dict[str, dict[str, Any]] = {}
    tracks['LEGACY_OBSERVED_REPLAY'] = {
        'track_label': 'LEGACY_OBSERVED_REPLAY', 'status': TRACK_STATUS['LEGACY_OBSERVED_REPLAY'],
        'estimand': 'paired difference of observed repeat-FP proportions x100 (frozen confirmation.py 623-649)',
        'is_corrected_excess': False, 'comparisons': legacy_rows,
        'provenance': {**common, 'source': 'frozen run_confirmation_frame output, unchanged'}}

    # ---- Track 2: fixed-reference corrected excess (vendored + per-draw check)
    payload, validation = correction.build_correction_payload(results, manifest)
    per_draw = []
    for item in payload['comparisons']:
        fixed = item['fixed_null_excess_persistence_correction']
        if fixed.get('status') == 'NOT_ESTIMABLE':
            per_draw.append({'comparison_index': item['comparison_index'], 'status': 'NOT_ESTIMABLE'})
            continue
        name = pair_name(item)
        _, differences = session.load_pair(name)
        shift = fixed['constant_shift_percentage_points']
        tail = (1.0 - manifest['equivalence']['ci_level']) / 2
        shifted = [float(d) + shift for d in differences.tolist()]
        low, high = (float(x) for x in np.quantile(shifted, [tail, 1 - tail]))
        t_low, t_high = fixed['unadjusted_90_percent_paired_entity_bootstrap_ci']
        margins = {m: {'translated': strict_equivalent(t_low, t_high, float(m)),
                       'per_draw': strict_equivalent(low, high, float(m))} for m in MARGINS}
        per_draw.append({'comparison_index': item['comparison_index'], 'pair': name,
                         'per_draw_interval': [low, high], 'translated_interval': [t_low, t_high],
                         'bitwise_equal': [low.hex(), high.hex()] == [float(t_low).hex(), float(t_high).hex()],
                         'ulp_distance': [ulp_distance(low, t_low), ulp_distance(high, t_high)],
                         'margin_classification_agrees': all(v['translated'] == v['per_draw'] for v in margins.values()),
                         'margins': margins})
    estimable = [r for r in per_draw if r.get('status') != 'NOT_ESTIMABLE']
    tracks['CORRECTED_FIXED_REFERENCE_EXCESS'] = {
        'track_label': 'CORRECTED_FIXED_REFERENCE_EXCESS',
        'status': TRACK_STATUS['CORRECTED_FIXED_REFERENCE_EXCESS'],
        'post_outcome_label': 'POST-OUTCOME FIXED-REFERENCE CORRECTION; not preregistered primary (prereg text not available to verify)',
        'propagates_reference_uncertainty': False,
        'correction_payload': payload, 'vendored_validation': validation,
        'per_draw_translation_check': {
            'comparisons': per_draw,
            'all_bitwise_equal': all(r['bitwise_equal'] for r in estimable),
            'max_ulp_distance': max((d for r in estimable for d in r['ulp_distance'] if d is not None), default=0.0),
            'all_margin_classifications_agree': all(r['margin_classification_agrees'] for r in estimable)},
        'historical_comparison': 'NOT_APPLICABLE_SYNTHETIC' if synthetic else
        'NOT_RUN_REQUIRES_SEPARATE_APPROVAL (aggregate CSV comparison only; historical arrays unavailable)',
        'provenance': {**common, 'vendored_module': str(VENDOR_PATH), 'vendored_sha256': VENDOR_SHA256,
                       'vendored_commit': VENDOR_COMMIT}}

    # ---- Track 3: analytic fixed reference (placeholder only)
    tracks['ANALYTIC_FIXED_REFERENCE_SENSITIVITY'] = {
        'track_label': 'ANALYTIC_FIXED_REFERENCE_SENSITIVITY',
        'status': TRACK_STATUS['ANALYTIC_FIXED_REFERENCE_SENSITIVITY'],
        'computed': False,
        'reason': 'Stage 20: proposed separately labelled calculation; no saved historical artifact; '
                  'requires separate approval and provenance review before any computation.',
        'provenance': {**common}}

    # ---- Track 4: re-estimated reference (historical aggregate only; NOT recomputed)
    hist = historical_counts()
    tracks['REESTIMATED_REFERENCE_SENSITIVITY'] = {
        'track_label': 'REESTIMATED_REFERENCE_SENSITIVITY',
        'status': TRACK_STATUS['REESTIMATED_REFERENCE_SENSITIVITY'],
        'computed_this_run': False,
        'reason': 'Expensive per-bootstrap analytic reference re-estimation is never run by the runner '
                  'or this report; historical per-draw arrays are not available in this package.',
        'historical_aggregate': hist,
        'historical_arrays_available': False,
        'comparison_with_this_run': 'NOT_APPLICABLE_SYNTHETIC' if synthetic else 'NOT_PERFORMED',
        'provenance': {**common, 'historical_engine_sha256': HISTORICAL_ENGINE_SHA256,
                       'historical_engine_source': f'{STAGE20_ZIP_NAME}: reference/existing_rq2_sensitivity_engine.py',
                       'stage20_zip_sha256': STAGE20_ZIP_SHA256,
                       'historical_csv': str(HISTORICAL_CSV.relative_to(ROOT)),
                       'historical_csv_sha256': hist['csv_sha256']}}

    for record in tracks.values():
        validate_track_record(record)
    out_dir.mkdir(parents=True, mode=0o700)
    index = {'schema': 'stage21-rq2-four-track-v1', 'tracks': {}}
    for label, record in tracks.items():
        directory = out_dir / label
        directory.mkdir(mode=0o700)
        body = json.dumps(record, indent=2, sort_keys=True, default=str, allow_nan=True) + '\n'
        (directory / 'track.json').write_text(body, encoding='utf-8')
        prov = json.dumps(record['provenance'], indent=2, sort_keys=True) + '\n'
        (directory / 'provenance.json').write_text(prov, encoding='utf-8')
        index['tracks'][label] = {'status': record['status'],
                                  'track_sha256': hashlib.sha256(body.encode()).hexdigest()}
    (out_dir / 'FOUR_TRACK_INDEX.json').write_text(json.dumps(index, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return {'index': index, 'tracks': tracks}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-folder', type=Path, required=True)
    p.add_argument('--results', type=Path, help='default: PRIVATE_frozen_results.json in run folder')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    results = a.results or (a.run_folder / 'PRIVATE_frozen_results.json')
    report = build_four_tracks(a.run_folder, results, a.out)
    print(json.dumps(report['index'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
