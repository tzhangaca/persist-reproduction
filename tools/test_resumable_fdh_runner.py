"""Private, synthetic-only parity/regression tests of Stage7 adapter.

Run: PYTHONPATH=frozen_repo/src pytest -q tools/test_resumable_fdh_runner.py
No private FDH dataset, prereg, or historical result needed.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'frozen_repo' / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from fp_persistence.config import load_manifest
from fp_persistence.confirmation import ExecutionControls, run_confirmation_frame
from fp_persistence.features import derive_common_temporal_features
from resumable_fdh_runner import (CheckpointSession, PauseAfterCheckpoint, atomic_json,
                                  checked_json, digest, frame_payload, identity_for,
                                  json_bytes, restore_frame, run_with_checkpoints,
                                  spec_metadata)


def synthetic():
    rows = []
    base = pd.Timestamp('2025-01-01')
    for day in range(100):
        for offset in range(8):
            eid = day * 8 + offset
            rows.append({'TRANSACTION_ID': eid,
                         'TX_DATETIME': base + pd.Timedelta(days=day, hours=offset * 3),
                         'CUSTOMER_ID': eid % 40,
                         'TX_AMOUNT': float(10 + eid % 17),
                         'TX_FRAUD': int(eid % 11 == 0)})
    f = pd.DataFrame(rows)
    return pd.concat([f, derive_common_temporal_features(f['TX_DATETIME'])], axis=1)


def clean_json(obj):
    return json.loads(json_bytes(obj))


def test_entity_frame_type_roundtrip():
    f = pd.DataFrame({'CUSTOMER_ID': pd.Series([2, 7, 11], dtype='int64'),
                      'eligible': [True, False, True],
                      'false_positive_count': [0, 1, 2]})
    pd.testing.assert_frame_equal(f, restore_frame(frame_payload(f)))


def test_checkpoint_integrity_and_tamper(tmp_path):
    out = tmp_path / 'test.json'
    atomic_json(out, {'hello': [1, 2]})
    assert checked_json(out) == {'hello': [1, 2]}
    data = json.loads(out.read_text())
    data['payload']['hello'] = [999]
    out.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match='INTEGRITY FAILURE'):
        checked_json(out)


def test_synthetic_pause_resume_exact_canonical_output(tmp_path):
    manifest = load_manifest(ROOT / 'frozen_repo/configs/implementation_manifest.yaml')
    controls = ExecutionControls(2, 2026091601, 2, 2026091602, synthetic_fixture=True)
    frame = synthetic()
    original_output = clean_json(run_confirmation_frame(
        frame, environment='fraud_detection_handbook', manifest=manifest, controls=controls))
    ident = identity_for(ROOT / 'frozen_repo/configs/implementation_manifest.yaml',
                         runtime={'test': 'synthetic only'}, controls=controls, fixture=True)
    session_a = CheckpointSession(tmp_path, ident, max_new_models=2)
    with pytest.raises(PauseAfterCheckpoint):
        run_with_checkpoints(frame, manifest, controls, session_a)
    assert len(list(session_a.model_dir.glob('*.json'))) == 2
    assert len(list(session_a.score_dir.glob('*.json'))) == 2
    session_b = CheckpointSession(tmp_path, ident, max_new_pairs=3)
    with pytest.raises(PauseAfterCheckpoint):
        run_with_checkpoints(frame, manifest, controls, session_b)
    assert len(list(session_b.model_dir.glob('*.json'))) == 20
    assert len(list(session_b.pair_dir.glob('*.json'))) == 3
    session_c = CheckpointSession(tmp_path, ident)
    resumed_output = clean_json(run_with_checkpoints(frame, manifest, controls, session_c))
    assert len(list(session_c.model_dir.glob('*.json'))) == 28
    assert len(list(session_c.pair_dir.glob('*.json'))) == 30
    from collections import deque
    dq = deque([('$', original_output, resumed_output)])
    diffs = []
    rounded = []
    while dq:
        path, a, b = dq.popleft()
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                diffs.append((path, 'keys', list(a.keys()), list(b.keys()))); continue
            dq.extend((path + '.' + str(k), a[k], b[k]) for k in a)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append((path, 'length', len(a), len(b))); continue
            dq.extend((path + '[' + str(i) + ']', u, v) for i, (u, v) in enumerate(zip(a, b)))
        elif isinstance(a, (float, int)) and isinstance(b, (float, int)) and not isinstance(a, bool) and not isinstance(b, bool):
            if math.isnan(a) and math.isnan(b):
                continue
            if math.isclose(a, b, rel_tol=0, abs_tol=1e-12):
                if a != b: rounded.append((path, float(a)-float(b)))
            else:
                diffs.append((path, 'numeric mismatch', a, b))
        elif a != b:
            diffs.append((path, 'mismatch', a, b))
        if len(diffs) >= 20:
            break
    assert not diffs, '\n'.join(str(x)[:400] for x in diffs)
    print('PARITY: all fields identical or within absolute 1e-12;',
          'rounding fields', len(rounded), 'max abs deviation',
          max([abs(x[1]) for x in rounded], default=0))
    # A fourth run entirely from cached results reproduces canonical object.
    session_d = CheckpointSession(tmp_path, ident)
    assert json_bytes(clean_json(run_with_checkpoints(frame, manifest, controls, session_d))) == json_bytes(resumed_output)
    assert session_d.new_models == 0
    assert session_d.new_pairs == 0


def test_score_only_recovery_skips_model_refit(tmp_path, monkeypatch):
    """A crash after score saving but before model evaluation must not retrain."""
    import fp_persistence.confirmation as confirm
    manifest = load_manifest(ROOT / 'frozen_repo/configs/implementation_manifest.yaml')
    controls = ExecutionControls(2, 2026091601, 2, 2026091602, synthetic_fixture=True)
    frame = synthetic()
    ident = identity_for(ROOT / 'frozen_repo/configs/implementation_manifest.yaml',
                         runtime={'test': 'synthetic only'}, controls=controls, fixture=True)
    canonical_evaluate = confirm.evaluate_model_scores

    def crash_after_scores(**kwargs):
        raise RuntimeError('injected crash after both scores saved')

    monkeypatch.setattr(confirm, 'evaluate_model_scores', crash_after_scores)
    session = CheckpointSession(tmp_path, ident)
    with pytest.raises(RuntimeError, match='injected crash'):
        run_with_checkpoints(frame, manifest, controls, session)
    key = 'LogisticRegression__20260916'
    assert session.score_paths(key)[0].exists()
    assert session.score_paths(key)[1].exists()
    assert not session.model_path(key).exists()
    monkeypatch.setattr(confirm, 'evaluate_model_scores', canonical_evaluate)
    original_fit = confirm.fit_binary_model

    def forbid_first_refit(spec, *args, **kwargs):
        if spec.configuration == 'LogisticRegression' and spec.seed == 20260916:
            raise AssertionError('first model unexpectedly retrained')
        return original_fit(spec, *args, **kwargs)

    monkeypatch.setattr(confirm, 'fit_binary_model', forbid_first_refit)
    resumed_session = CheckpointSession(tmp_path, ident, max_new_models=1)
    with pytest.raises(PauseAfterCheckpoint):
        run_with_checkpoints(frame, manifest, controls, resumed_session)
    assert resumed_session.model_path(key).exists()


def test_stage6_frozen_sha58_source_unchanged():
    import portable_fdh_runner
    assert portable_fdh_runner.source_checks() == []
