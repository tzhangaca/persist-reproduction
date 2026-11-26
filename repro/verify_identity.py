#!/usr/bin/env python3
"""Verify input and protocol identity before any run (reads no data rows).

Checks: (1) the 58 frozen research files (commit 7752866) against the pinned manifest;
(2) every package file against SHA256SUMS.txt; (3) the pinned runtime versions;
(4) optionally the FDH CSV SHA-256, the preregistration document, and the kernel parity receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import portable_fdh_runner as original  # noqa: E402


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, help='FDH CSV to hash (optional)')
    ap.add_argument('--prereg', type=Path, help='preregistration v3 document (optional; embargoed)')
    ap.add_argument('--parity-receipt', type=Path, help='KERNEL_PARITY_RECEIPT.json to verify (optional)')
    a = ap.parse_args(argv)
    out, blockers = {}, []
    errors = original.source_checks()
    out['frozen_code'] = {'commit': original.COMMIT, 'files': 58, 'errors': errors}
    blockers += errors
    sums = ROOT / 'SHA256SUMS.txt'
    pkg_errors = []
    if sums.is_file():
        for line in sums.read_text().splitlines():
            digest, rel = line.split('  ', 1)
            p = ROOT / rel
            if not p.is_file() or sha(p) != digest:
                pkg_errors.append(rel)
    else:
        pkg_errors.append('SHA256SUMS.txt missing')
    out['package_files'] = {'errors': pkg_errors}
    blockers += [f'package file mismatch: {e}' for e in pkg_errors]
    rt = original.runtime()
    mismatch = {k: (rt.get(k), v) for k, v in original.VERSIONS.items() if rt.get(k) != v}
    out['runtime'] = {'observed': rt, 'pinned': original.VERSIONS, 'mismatches': mismatch}
    if mismatch:
        blockers.append('runtime version mismatch (full reproduction requires the pinned versions)')
    if a.data:
        d = sha(a.data) if a.data.is_file() else None
        out['fdh_data'] = {'sha256': d, 'expected': original.DATA_SHA, 'match': d == original.DATA_SHA}
        if d != original.DATA_SHA:
            blockers.append('FDH data SHA-256 mismatch')
    if a.prereg:
        d = sha(a.prereg) if a.prereg.is_file() else None
        out['preregistration'] = {'sha256': d, 'expected': original.PREREG_SHA, 'match': d == original.PREREG_SHA}
        if d != original.PREREG_SHA:
            blockers.append('preregistration SHA-256 mismatch')
    else:
        out['preregistration'] = {'status': 'NOT_SUPPLIED (embargoed; not needed by the computation)',
                                  'expected_sha256': original.PREREG_SHA}
    if a.parity_receipt:
        from stage21_parity import verify_receipt
        try:
            out['parity_receipt'] = {'status': 'VALID', **{k: v for k, v in verify_receipt(a.parity_receipt).items()
                                                           if k == 'receipt_sha256'}}
        except Exception as e:  # noqa: BLE001
            out['parity_receipt'] = {'status': 'INVALID', 'error': str(e)}
            blockers.append('parity receipt invalid for these sources/runtime')
    out['status'] = 'IDENTITY_VERIFIED' if not blockers else 'BLOCKED'
    out['blockers'] = blockers
    print(json.dumps(out, indent=2))
    return 0 if not blockers else 2


if __name__ == '__main__':
    raise SystemExit(main())
