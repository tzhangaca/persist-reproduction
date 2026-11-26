#!/usr/bin/env python3
"""Compare a reproduced FDH result file with the frozen September 2026 record (read-only).

Adapted from the private G4 comparison. Compares every leaf with float.hex (bitwise); attributes
differences inside RandomForest runs separately, because the frozen RF configuration
(n_jobs=-1) is known not to be bitwise reproducible across executions.

  python repro/compare_to_published.py --reproduced RUN/PRIVATE_frozen_results.json \
      [--four-tracks TRACKS_DIR] --out comparison.json

Verdicts:
  REPRODUCED_BITWISE                 all leaves equal
  REPRODUCED_NON_RF_BITWISE          only RandomForest leaves differ (expected; see manuscript)
  NOT_REPRODUCED                     some non-RF leaf differs (inspect 'non_rf_differences')
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / 'expected'
MARGINS = ('0.82', '0.5', '0.75', '1.0')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def is_rf(node):
    return isinstance(node, dict) and any(node.get(k) == 'RandomForest' for k in ('family', 'configuration', 'model'))


def walk(p, a, b, out, rf=False):
    rf = rf or is_rf(a) or is_rf(b) or 'RandomForest' in p
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            out.append({'path': p, 'kind': 'keys', 'only_reproduced': sorted(set(a) - set(b)),
                        'only_expected': sorted(set(b) - set(a)), 'rf': rf})
        for k in sorted(set(a) & set(b)):
            walk(f'{p}.{k}', a[k], b[k], out, rf)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({'path': p, 'kind': 'length', 'reproduced': len(a), 'expected': len(b), 'rf': rf})
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(f'{p}[{i}]', x, y, out, rf)
    elif isinstance(a, float) or isinstance(b, float):
        num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
        if not num or float(a).hex() != float(b).hex():
            out.append({'path': p, 'kind': 'float', 'reproduced': a, 'expected': b, 'rf': rf,
                        'abs_difference': abs(float(a) - float(b)) if num else None})
    elif a != b:
        out.append({'path': p, 'kind': 'value', 'reproduced': a, 'expected': b, 'rf': rf})


def leaves(a):
    if isinstance(a, dict):
        return sum(leaves(v) for v in a.values())
    if isinstance(a, list):
        return sum(leaves(v) for v in a)
    return 1


def decisions(c):
    return {'0.82': c['equivalent_at_primary_margin_0_82_pp'], **c['sensitivity_margin_assessments']}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reproduced', type=Path, required=True)
    ap.add_argument('--four-tracks', type=Path, help='output folder of tools/rq2_four_track_report.py')
    ap.add_argument('--expected-dir', type=Path, default=EXPECTED)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    ours = json.loads(a.reproduced.read_text())
    hist = json.loads((a.expected_dir / 'results.json').read_text())
    sections, all_diffs = {}, []
    for key in sorted(set(ours) | set(hist)):
        if key not in ours or key not in hist:
            sections[key] = {'present_reproduced': key in ours, 'present_expected': key in hist}
            all_diffs.append({'path': f'$.{key}', 'kind': 'section', 'rf': False})
            continue
        d = []
        walk(f'$.{key}', ours[key], hist[key], d)
        all_diffs += d
        sections[key] = {'leaves_expected': leaves(hist[key]), 'n_differences': len(d),
                         'n_rf_attributed': sum(x['rf'] for x in d), 'n_non_rf': sum(not x['rf'] for x in d)}
    non_rf = [x for x in all_diffs if not x['rf']]
    rf = [x for x in all_diffs if x['rf']]
    pairs = []
    for i, (x, y) in enumerate(zip(ours['rq2']['comparisons'], hist['rq2']['comparisons']), 1):
        pairs.append({'index': i, 'decisions_match': decisions(x) == decisions(y),
                      'estimate_bitwise': float(x['paired_difference_percentage_points']).hex()
                      == float(y['paired_difference_percentage_points']).hex()})
    counts = {m: {'reproduced': sum(decisions(c)[m] for c in ours['rq2']['comparisons']),
                  'expected': sum(decisions(c)[m] for c in hist['rq2']['comparisons'])} for m in MARGINS}
    rf_sha = [{'run': f"{r['family']}__{r['seed']}",
               'ordered_alert_sha256_match': r.get('alert_set_sha256') == h.get('alert_set_sha256')}
              for r, h in zip(ours['rq1_cross_family']['runs'], hist['rq1_cross_family']['runs'])
              if r.get('family') == 'RandomForest']
    report = {
        'schema': 'fdh-reproduction-comparison-v1',
        'expected_sha256': {'results.json': sha(a.expected_dir / 'results.json')},
        'reproduced_sha256': sha(a.reproduced),
        'verdict': ('REPRODUCED_BITWISE' if not all_diffs else
                    'REPRODUCED_NON_RF_BITWISE' if not non_rf else 'NOT_REPRODUCED'),
        'sections': sections, 'non_rf_differences': non_rf[:200],
        'rf_differences': {'count': len(rf), 'max_abs_numeric': max([x.get('abs_difference') or 0 for x in rf], default=0.0),
                           'sample': rf[:40], 'ordered_alert_hashes': rf_sha},
        'rq2_legacy': {'all_decisions_match': all(p['decisions_match'] for p in pairs),
                       'all_estimates_bitwise': all(p['estimate_bitwise'] for p in pairs),
                       'equivalent_counts': counts},
    }
    if a.four_tracks:
        corr = json.loads((a.expected_dir / 'rq2_excess_correction.json').read_text())
        t2 = json.loads((a.four_tracks / 'CORRECTED_FIXED_REFERENCE_EXCESS' / 'track.json').read_text())
        d = []
        walk('$', t2['correction_payload'], corr, d)
        report['rq2_corrected_fixed_reference'] = {
            'expected_sha256': sha(a.expected_dir / 'rq2_excess_correction.json'),
            'bitwise_equal': not d, 'n_differences': len(d), 'differences': d[:40],
            'equivalent_counts': {m: sum(decisions(c['fixed_null_excess_persistence_correction'])[m]
                                         for c in t2['correction_payload']['comparisons']) for m in MARGINS}}
    a.out.write_text(json.dumps(report, indent=2, default=str) + '\n')
    brief = {k: report[k] for k in ('verdict', 'rq2_legacy')}
    brief['sections'] = {k: v.get('n_differences') for k, v in sections.items()}
    brief['rf_differences'] = {k: report['rf_differences'][k] for k in ('count', 'max_abs_numeric', 'ordered_alert_hashes')}
    if 'rq2_corrected_fixed_reference' in report:
        brief['corrected_bitwise_equal'] = report['rq2_corrected_fixed_reference']['bitwise_equal']
    print(json.dumps(brief, indent=1, default=str))
    return 0 if report['verdict'] != 'NOT_REPRODUCED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
