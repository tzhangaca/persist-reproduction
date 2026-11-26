"""Stage 21: accelerated mode is refused without a bound full-2000 PASS receipt.

The receipts written here are SYNTHETIC TEST OBJECTS used only to exercise the
binding logic; the real receipt is produced by ``stage21_parity.py --write-receipt``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import resumable_fdh_runner as runner
import stage21_parity as parity


def _fake_receipt(path, **overrides):
    receipt = {'schema': parity.RECEIPT_SCHEMA, 'status': 'PASS', 'replicates': parity.FULL_REPLICATES,
               'results': {'all_pass': True}, 'binding': parity.binding_identity(),
               'note': 'TEST OBJECT ONLY; not a parity result'}
    receipt.update(overrides)
    path.write_text(json.dumps(receipt, default=str), encoding='utf-8')
    return path


def test_missing_receipt_refused(tmp_path):
    with pytest.raises(parity.AccelerationNotAuthorized, match='missing'):
        parity.verify_receipt(tmp_path / 'absent.json')


def test_bound_pass_receipt_accepted(tmp_path):
    assert parity.verify_receipt(_fake_receipt(tmp_path / 'r.json'))['receipt_sha256']


@pytest.mark.parametrize('overrides', [{'status': 'FAIL'}, {'replicates': 1999},
                                       {'results': {'all_pass': False}}, {'schema': 'other'}])
def test_non_pass_receipts_refused(tmp_path, overrides):
    with pytest.raises(parity.AccelerationNotAuthorized):
        parity.verify_receipt(_fake_receipt(tmp_path / 'r.json', **overrides))


def test_binding_mismatch_refused(tmp_path):
    binding = parity.binding_identity()
    binding['kernel_sha256']['tools/accelerated_kernels.py'] = '0' * 64
    with pytest.raises(parity.AccelerationNotAuthorized, match='binding mismatch'):
        parity.verify_receipt(_fake_receipt(tmp_path / 'r.json', binding=binding))
    binding = parity.binding_identity()
    binding['runtime']['numpy'] = '0.0.0'
    with pytest.raises(parity.AccelerationNotAuthorized, match='runtime'):
        parity.verify_receipt(_fake_receipt(tmp_path / 'r.json', binding=binding))


def test_runner_refuses_acceleration_before_touching_data(tmp_path):
    # The output parent must exist and lie OUTSIDE the package, so the runner's
    # own path rules pass and the parity-receipt check is what actually refuses.
    import tempfile
    outside = Path(tempfile.mkdtemp(prefix='stage21_receipt_test_'))
    root = runner.original.ROOT.resolve()
    assert outside.resolve() != root and root not in outside.resolve().parents
    out = outside / 'never_created'
    calls = []
    original_preflight = runner.original.preflight
    runner.original.preflight = lambda args: calls.append(args) or original_preflight(args)
    try:
        with pytest.raises(parity.AccelerationNotAuthorized, match='missing parity receipt'):
            runner.main(['--run', '--kernels', 'accelerated', '--acknowledge-private',
                         '--data', str(outside / 'no_such_fdh.csv'), '--prereg', str(outside / 'no_prereg.md'),
                         '--private-output', str(out), '--parity-receipt', str(outside / 'absent.json')])
    finally:
        runner.original.preflight = original_preflight
    assert calls == [], 'preflight (which hashes --data) must not run before the receipt check'
    assert not out.exists()
    outside.rmdir()


def test_real_accelerated_identity_requires_receipt():
    from fp_persistence.confirmation import ExecutionControls
    controls = ExecutionControls(2000, 1, 2000, 2)
    with pytest.raises(RuntimeError, match='ACCELERATION_NOT_AUTHORIZED'):
        runner.identity_for(runner.original.FROZEN / 'configs/implementation_manifest.yaml',
                            runtime={}, controls=controls, kernel_mode='accelerated')
