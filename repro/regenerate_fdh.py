#!/usr/bin/env python3
"""Regenerate the FDH synthetic confirmation dataset and verify its SHA-256.

Uses the UNMODIFIED frozen generator module (frozen_repo/src/fp_persistence/fdh_generation.py,
commit 7752866) through its own public functions:
  extract_authoritative_functions -> generate_dataset(**GENERATOR_PARAMETERS) -> add_frauds
  -> validate_generated_transactions -> serialize_transactions -> sha256_file.

Difference from the frozen one-time entry point ``generate_fdh_confirmation``: that function
also gates on the preregistration document's SHA-256 and on manifest state "not_executed".
The preregistration is embargoed and the manifest already records the completed generation,
so this script applies every OTHER gate (pinned upstream commit, notebook SHA-256, generator
parameters and RNG scheme from the frozen manifest, pinned runtime) and then compares the
output bytes against the frozen dataset hash. The preregistration document is not read.

The upstream generator (Fraud-Detection-Handbook, GPL-3.0 code) is NOT bundled: clone it
yourself (see README). Nothing is uploaded; output is written only to --output.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from import_identity import import_frozen_package  # noqa: E402

EXPECTED_DATA_SHA256 = '4f04feb3195e896df50f5047020dfbc54592345ed3bf4f064f2e9d6ca2e6153e'
UPSTREAM_URL = 'https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook'
NOTEBOOK = Path('Chapter_3_GettingStarted') / 'SimulatedDataset.ipynb'
PINNED_RUNTIME = {'python': '3.10.19', 'numpy': '2.2.5', 'pandas': '2.3.3'}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--handbook-repo', type=Path, required=True,
                   help=f'local clone of {UPSTREAM_URL} checked out at the pinned commit')
    p.add_argument('--output', type=Path, required=True, help='new CSV path (must not exist)')
    p.add_argument('--allow-runtime-mismatch', action='store_true',
                   help='continue with unpinned numpy/pandas/python (result then labelled UNPINNED)')
    a = p.parse_args(argv)
    out = a.output.expanduser().resolve()
    if out.exists():
        p.error('refusing to overwrite existing output')
    if not out.parent.is_dir():
        p.error('output parent directory must exist')

    loaded = import_frozen_package(ROOT / 'frozen_repo', ROOT / 'manifests' / 'pinned_frozen_git_manifest.json')
    import numpy as np
    import pandas as pd
    from fp_persistence import fdh_generation as g
    from fp_persistence.config import load_manifest

    runtime = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
    runtime_ok = runtime == PINNED_RUNTIME
    blockers = []
    repo = a.handbook_repo.expanduser().resolve()
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != g.GENERATOR_COMMIT:
        blockers.append(f'upstream commit {head} != pinned {g.GENERATOR_COMMIT}')
    nb = repo / NOTEBOOK
    nb_sha = g.sha256_file(nb) if nb.is_file() else None
    if nb_sha != g.GENERATOR_NOTEBOOK_SHA256:
        blockers.append('generator notebook SHA-256 mismatch')
    manifest = load_manifest(ROOT / 'frozen_repo' / 'configs' / 'implementation_manifest.yaml')
    gen = manifest['datasets']['fraud_detection_handbook']['generator']
    if gen.get('generator_parameters') != g.GENERATOR_PARAMETERS or gen.get('generator_seed') != g.SOURCE_RNG_SCHEME:
        blockers.append('frozen manifest generator parameters / RNG scheme mismatch')
    if gen.get('generated_data_hash') != EXPECTED_DATA_SHA256:
        blockers.append('frozen manifest data hash differs from expected')
    if not runtime_ok and not a.allow_runtime_mismatch:
        blockers.append(f'runtime {runtime} != pinned {PINNED_RUNTIME}')
    if blockers:
        print(json.dumps({'status': 'BLOCKED', 'blockers': blockers, 'runtime': runtime}, indent=2))
        return 2

    t0 = time.monotonic()
    functions = g.extract_authoritative_functions(nb)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        customers, terminals, transactions = functions['generate_dataset'](**g.GENERATOR_PARAMETERS)
        transactions = functions['add_frauds'](customers, terminals, transactions)
    serialized = g.validate_generated_transactions(transactions)
    with tempfile.NamedTemporaryFile(prefix='.fdh.', suffix='.csv.tmp', dir=out.parent, delete=False) as h:
        tmp = Path(h.name)
    try:
        g.serialize_transactions(serialized, tmp)
        digest = g.sha256_file(tmp)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    elapsed = time.monotonic() - t0
    match = digest == EXPECTED_DATA_SHA256
    receipt = {
        'status': ('FDH_REGENERATED_SHA256_MATCH' if match else 'FDH_REGENERATED_SHA256_MISMATCH')
                  + ('' if runtime_ok else '_UNPINNED_RUNTIME'),
        'output_sha256': digest, 'expected_sha256': EXPECTED_DATA_SHA256, 'sha256_match': match,
        'rows': int(len(serialized)), 'elapsed_seconds': round(elapsed, 1),
        'upstream_commit': head, 'notebook_sha256': nb_sha,
        'generator_parameters': g.GENERATOR_PARAMETERS, 'runtime': runtime, 'runtime_pinned': runtime_ok,
        'frozen_modules_verified': len(loaded),
        'preregistration_gate': 'NOT_APPLIED_DOCUMENT_EMBARGOED (document not read; not needed by generation)',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    }
    Path(str(out) + '.receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return 0 if match else 1


if __name__ == '__main__':
    raise SystemExit(main())
