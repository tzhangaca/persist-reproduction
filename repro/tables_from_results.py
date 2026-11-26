#!/usr/bin/env python3
"""Regenerate manuscript RQ2 seed-stability values and Supplementary Table S4 from a results file.

Input: a frozen-format results JSON (the bundled expected/results.json, or a reproduced
PRIVATE_frozen_results.json). No statistic is recomputed; values are read and formatted.
Outputs into --out-dir:
  FDH_RQ2_Alert_Overlap_Churn_Frozen.csv  (byte-compared with aggregate_results/ copy)
  rq2_seed_stability_table.tex            (rows of manuscript Table tab:rq2_seed_stability)
  rq2_S4_rows.tex                         (30 rows of Supplementary Table S4)
  MODEL_COMPARISON_RESULTS_numeric_check.json (Figure A/D source CSV vs this results file)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SHORT = {'LGBM-Base': 'Base', 'LGBM-Small': 'Small', 'LGBM-Large': 'Large'}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', type=Path, default=ROOT / 'expected' / 'results.json')
    ap.add_argument('--out-dir', type=Path, required=True)
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    H = json.loads(a.results.read_text())
    comps = H['rq2']['comparisons']
    rows = [{'pair_number': i, 'comparison_type': c['comparison_type'],
             'left': f"{c['left']['configuration']}__{c['left']['seed']}",
             'right': f"{c['right']['configuration']}__{c['right']['seed']}",
             'alert_set_jaccard': repr(c['alert_set_jaccard']), 'alert_churn': repr(c['alert_churn'])}
            for i, c in enumerate(comps, 1)]
    out_csv = a.out_dir / 'FDH_RQ2_Alert_Overlap_Churn_Frozen.csv'
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s4 = []
    for i, c in enumerate(comps, 1):
        l, r = c['left'], c['right']
        s4.append(f"{i} & {SHORT[l['configuration']]} {l['seed']} vs.\\ {SHORT[r['configuration']]} {r['seed']} & "
                  f"{c['alert_set_jaccard']:.4f} & {c['alert_churn']:.4f} \\\\")
    (a.out_dir / 'rq2_S4_rows.tex').write_text('\n'.join(s4) + '\n')
    table, checks = [], {}
    for conf in ('LGBM-Base', 'LGBM-Small', 'LGBM-Large'):
        s = H['rq2']['seed_stability_summaries'][conf]
        within = [c for c in comps if c['comparison_type'].startswith('within') and c['left']['configuration'] == conf]
        js = [c['alert_set_jaccard'] for c in within]
        ch = [c['alert_churn'] for c in within]
        table.append(f"{SHORT[conf]} & {s['mean']:.3f} & {s['sd']:.3f} & {s['range'][0]:.3f}--{s['range'][1]:.3f} & "
                     f"{min(js):.3f}--{max(js):.3f} & {min(ch):.3f}--{max(ch):.3f} \\\\")
        checks[conf] = {'sd_equals_sample_sd_of_seed_estimates':
                        round(statistics.stdev(s['individual_seed_estimates'].values()), 12) == round(s['sd'], 12)}
    across = [c for c in comps if not c['comparison_type'].startswith('within')]
    table.append(f"% between-configuration: Jaccard {min(c['alert_set_jaccard'] for c in across):.3f}--"
                 f"{max(c['alert_set_jaccard'] for c in across):.3f}, churn {min(c['alert_churn'] for c in across):.3f}--"
                 f"{max(c['alert_churn'] for c in across):.3f}")
    (a.out_dir / 'rq2_seed_stability_table.tex').write_text('\n'.join(table) + '\n')
    published = ROOT / 'aggregate_results' / 'FDH_RQ2_Alert_Overlap_Churn_Frozen.csv'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    fig = ROOT / 'manuscript_outputs' / 'figure_scripts' / 'source_data' / 'MODEL_COMPARISON_RESULTS.csv'
    runs = {(r['family'], str(r['seed'])): r for r in H['rq1_cross_family']['runs']}
    fig_check = {'rows': 0, 'max_abs_difference': 0.0, 'missing': []}
    fields = {'pr_auc': ('metrics', 'pr_auc'), 'roc_auc': ('metrics', 'roc_auc'),
              'eligible_entity_count': ('primary_rq1', 'eligible_entity_count'),
              'repeated_fp_entity_count': ('primary_rq1', 'repeated_fp_entity_count'),
              'observed_repeat_fp_proportion': ('primary_rq1', 'observed_repeat_fp_proportion'),
              'reference_expected_repeat_fp_proportion': ('primary_rq1', 'null_expected_repeat_fp_proportion'),
              'excess_repeat_fp_percentage_points': ('primary_rq1', 'excess_repeat_fp_percentage_points')}
    for r in csv.DictReader(fig.open()):
        run = runs.get((r['family'], r['seed']))
        if run is None:
            fig_check['missing'].append(f"{r['family']}__{r['seed']}")
            continue
        fig_check['rows'] += 1
        for col, (blk, key) in fields.items():
            fig_check['max_abs_difference'] = max(fig_check['max_abs_difference'], abs(float(r[col]) - float(run[blk][key])))
    (a.out_dir / 'MODEL_COMPARISON_RESULTS_numeric_check.json').write_text(json.dumps(fig_check, indent=2) + '\n')
    summary = {'results_sha256': sha(a.results),
               'S4_csv_byte_identical_to_manuscript_copy': sha(out_csv) == sha(published),
               'seed_stability_checks': checks, 'figure_A_D_source_check': fig_check}
    print(json.dumps(summary, indent=2))
    return 0 if (summary['S4_csv_byte_identical_to_manuscript_copy'] and all(v['sd_equals_sample_sd_of_seed_estimates'] for v in checks.values()) and fig_check['rows'] == 12 and not fig_check['missing'] and fig_check['max_abs_difference'] <= 1e-8) else 1


if __name__ == '__main__':
    raise SystemExit(main())
