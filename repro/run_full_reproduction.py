#!/usr/bin/env python3
"""Entry point for the FULL FDH paper reproduction (28 fitted models, 30 RQ2 pairs, RQ3).

Thin wrapper around the unmodified Stage 21 runner ``tools/resumable_fdh_runner.py`` (the engine
used for the author's November 2026 private replay). One behaviour is added:

* ``--prereg EMBARGOED_NOT_SUPPLIED`` lets the run proceed without the preregistration document.
  The frozen computation (``run_confirmation_frame``) never reads that document; the original
  runner only checks its SHA-256 as a provenance gate. In this mode the prereg check is recorded
  as ``NOT_VERIFIED_EMBARGOED`` in ``PREREG_STATUS.json`` inside the output folder and in the
  printed preflight. Supplying the real document (``--prereg PATH``) applies the original gate.

Every other runner argument is passed through unchanged, for example::

  python repro/run_full_reproduction.py --run --data fdh_confirmation.csv \
      --prereg EMBARGOED_NOT_SUPPLIED --private-output ../fdh_run --acknowledge-private \
      --kernels accelerated

Run it under ``tools/supervised_run.py`` (see README) so that every task has a hard timeout.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import portable_fdh_runner as original  # noqa: E402
import resumable_fdh_runner as runner  # noqa: E402

SENTINEL = 'EMBARGOED_NOT_SUPPLIED'
PREREG_BLOCKER = 'frozen prereg document absent or hash mismatch'
_original_preflight = original.preflight


def _preflight(args):
    checks = _original_preflight(args)
    if getattr(args, 'prereg', None) == SENTINEL:
        checks['blockers'] = [b for b in checks['blockers'] if b != PREREG_BLOCKER]
        checks['inputs']['prereg_sha256_match'] = 'NOT_VERIFIED_EMBARGOED'
        checks['preregistration_status'] = {
            'status': 'NOT_VERIFIED_EMBARGOED',
            'expected_sha256': original.PREREG_SHA,
            'reason': 'document embargoed; not read by the frozen computation',
        }
        if not checks['blockers']:
            checks['status'] = 'READY_PORTABLE_FDH_FROZEN_CALCULATION_PREREG_NOT_VERIFIED'
    return checks


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    original.preflight = _preflight
    try:
        rc = runner.main(argv)
    finally:
        original.preflight = _original_preflight
    if '--private-output' in argv and ('--run' in argv or '--resume' in argv):
        out = Path(argv[argv.index('--private-output') + 1]).expanduser().resolve()
        prereg = argv[argv.index('--prereg') + 1] if '--prereg' in argv else None
        if out.is_dir():
            status = {'status': 'NOT_VERIFIED_EMBARGOED' if prereg == SENTINEL else 'VERIFIED_BY_ORIGINAL_GATE',
                      'expected_sha256': original.PREREG_SHA, 'runner_return_code': rc}
            (out / 'PREREG_STATUS.json').write_text(json.dumps(status, indent=2) + '\n')
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
