#!/usr/bin/env python3
"""Portable experimental entrypoint for the pinned FDH computation.

This is a PRIVATE research tool, not the historical pre-outcome runner.
It executes the frozen run_confirmation_frame function without changing it.
No raw data or prereg text is bundled. The --preflight path reads only metadata,
source fingerprints, and data SHA256; --run explicitly enables outcome analysis.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'frozen_repo'
COMMIT='775286696ce0523555a9c996d5f51843df78ff07'
TREE='48a0555c674bbd7b55e6adc6e8e805e0febb4be8'
PREREG_SHA='63038e6e41cb26ecbdd831f1e720ced1426c075f6c6dd5dfe0c7d7e300a25c71'
DATA_SHA='4f04feb3195e896df50f5047020dfbc54592345ed3bf4f064f2e9d6ca2e6153e'
VERSIONS={'python':'3.10.19','numpy':'2.2.5','pandas':'2.3.3','scipy':'1.15.3','scikit-learn':'1.7.2','lightgbm':'4.6.0','PyYAML':'6.0.3','pytest':'9.1.1'}

def sha(path):
    d=hashlib.sha256()
    with path.open('rb') as h:
        for chunk in iter(lambda:h.read(1048576),b''):d.update(chunk)
    return d.hexdigest()

def runtime():
    x={'python':platform.python_version()}
    for pkg in VERSIONS:
        if pkg=='python':continue
        try:x[pkg]=version(pkg)
        except PackageNotFoundError:x[pkg]=None
    return x

def source_checks():
    man=json.loads((ROOT/'manifests/pinned_frozen_git_manifest.json').read_text())
    errors=[]
    if (man.get('commit'),man.get('tree'),man.get('included_files'))!=(COMMIT,TREE,58):errors.append('pinned manifest metadata invalid')
    for row in man['files']:
        p=FROZEN/row['path']
        if not p.is_file() or p.stat().st_size!=row['size'] or sha(p)!=row['sha256']:
            errors.append('pinned code mismatch '+row['path'])
    return errors

def preflight(args):
    # Only source and hash checks. No rows or labels are loaded at this stage.
    data=Path(args.data).expanduser()
    prereg=Path(args.prereg).expanduser()
    issues=source_checks()
    data_exists=data.is_file()
    prereg_exists=prereg.is_file()
    data_match=data_exists and sha(data)==DATA_SHA
    prereg_match=prereg_exists and sha(prereg)==PREREG_SHA
    if not data_match:issues.append('FDH data absent or hash mismatch')
    if not prereg_match:issues.append('frozen prereg document absent or hash mismatch')
    current=runtime(); matched={k:current.get(k)==v for k,v in VERSIONS.items()}
    if not all(matched.values()):issues.append('frozen Python environment version mismatch')
    output={'status':'READY_PORTABLE_FDH_FROZEN_CALCULATION' if not issues else 'BLOCKED',
            'computation':'FROZEN_RQ1_RQ2_RQ3_28_MODELS_NOT_POSTCONFIRMATORY_EXTENSION',
            'source':{'commit':COMMIT,'tree':TREE,'58_file_hash_errors':[s for s in issues if s.startswith('pinned')]},
            'inputs':{'fdh_data_exists':data_exists,'fdh_data_sha256_match':bool(data_match),
                      'prereg_exists':prereg_exists,'prereg_sha256_match':bool(prereg_match)},
            'runtime':current,'runtime_matches':matched,'blockers':issues,
            'privacy':'Preflight does not read FDH transaction rows; do not publish CSV or prereg document.'}
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,help='local fdh_confirmation.csv (never copied or uploaded)')
    p.add_argument('--prereg',required=True,help='original prereg v3 from private Stage 5 recovery')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--run',action='store_true',help='execute frozen analysis on private FDH CSV')
    p.add_argument('--private-output',type=Path,help='new, nonexistent local directory for private results')
    p.add_argument('--acknowledge-private',action='store_true',help='required for --run')
    a=p.parse_args()
    checks=preflight(a)
    if a.preflight:
        print(json.dumps(checks,indent=2));return 0 if checks['status'].startswith('READY') else 2
    if checks['blockers']:
        print(json.dumps(checks,indent=2));return 2
    if not a.acknowledge_private or not a.private_output:
        p.error('--run requires --private-output and --acknowledge-private')
    dest=a.private_output.expanduser().resolve()
    if dest.exists():p.error('refusing to overwrite existing output directory')
    if dest==ROOT or ROOT in dest.parents:p.error('private output cannot be written into the code package')
    if not dest.parent.is_dir():p.error('output parent must exist')
    # Import canonical frozen computational modules after checks, with frozen manifest and replicates.
    sys.path.insert(0,str(FROZEN/'src'))
    from fp_persistence.config import load_manifest
    from fp_persistence.confirmation import ExecutionControls,load_environment_data,run_confirmation_frame,_json_default
    manifest=load_manifest(FROZEN/'configs/implementation_manifest.yaml')
    if manifest['access_provenance']['outcome_analysis_started'] is not True:
        raise RuntimeError('frozen manifest does not authorize completed outcome analysis')
    frozen_dataset_sha=manifest['datasets']['fraud_detection_handbook']['generator']['generated_data_hash']
    if frozen_dataset_sha!=DATA_SHA:raise RuntimeError('FDH manifest data SHA mismatch')
    controls=ExecutionControls(manifest['null_reference']['permutation_replicates'],
        manifest['null_reference']['rng_seed'],manifest['bootstrap']['replicates'],
        manifest['bootstrap']['rng_seed'],False)
    raw=load_environment_data('fraud_detection_handbook',[Path(a.data).expanduser()],manifest)
    results=run_confirmation_frame(raw,environment='fraud_detection_handbook',manifest=manifest,controls=controls)
    # Create output only after successful computation. All research outputs are PRIVATE.
    dest.mkdir(parents=False,exist_ok=False)
    (dest/'PRIVATE_frozen_results.json').write_text(json.dumps(results,default=_json_default,indent=2,allow_nan=False)+'\n')
    # Summary contains only aggregate metrics and no account/event identifiers.
    def brief(run):
        pri=run.get('primary_rq1',{})
        return {'family_or_configuration':run.get('family',run.get('configuration',run.get('model'))),
                'seed':run.get('seed'), 'roc_auc':run.get('metrics',{}).get('roc_auc'),
                'pr_auc':run.get('metrics',{}).get('pr_auc'), 'selected_false_positive_count':run.get('exact_budget',{}).get('k'),
                'eligible_entity_count':pri.get('eligible_entity_count'),
                'repeated_entity_count':pri.get('repeated_fp_entity_count'),
                'excess_persistence_pp':pri.get('excess_repeat_fp_percentage_points')}
    out={'status':'FROZEN_FDH_CALCULATION_COMPLETED_NOT_YET_PAPER_MATCH_VERIFIED',
         'scientific_scope':'frozen 28 fitted runs RQ1/RQ2/RQ3; excludes post-confirmatory 20-seed extension and corrected RQ2 bootstrap',
         'frozen_commit':COMMIT,'frozen_tree':TREE,'data_sha256':DATA_SHA,
         'prereg_sha256':PREREG_SHA,'runtime':checks['runtime'],
         'rq1_runs':[brief(x) for x in results['rq1_cross_family']['runs']],
         'rq2_pair_count':results['rq2']['pair_count'],
         'rq3_run_count':len(results['rq3']['runs']),
         'fitted_run_count':len(results['fitted_model_runs']),
         'comparison_needs_historical_reference':True,
         'privacy_note':'Do not share the full PRIVATE_frozen_results.json without reviewing all fields.'}
    safe=dest/'shareable_frozen_FDH_aggregate_summary.json'
    safe.write_text(json.dumps(out,indent=2,allow_nan=False,default=_json_default)+'\n')
    print(json.dumps({'status':out['status'],'fitted_run_count':out['fitted_run_count'],
                      'rq2_pair_count':out['rq2_pair_count'],'private_output':str(dest),
                      'shareable_summary':str(safe)},indent=2))
    return 0
if __name__=='__main__':raise SystemExit(main())
