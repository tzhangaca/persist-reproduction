"""Stage 21: complete RQ2 draws persist, round-trip exactly, and fail closed."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

import resumable_fdh_runner as runner
from conftest import deep_differences


def _pairs(run):
    return sorted(p.stem for p in run['session'].pair_dir.glob('*.json'))


@pytest.mark.time_limit(180)
def test_all_pairs_store_complete_draws(frozen_run):
    pairs = _pairs(frozen_run)
    assert len(pairs) == 30, 'synthetic fixture must make every RQ2 pair estimable'
    refs = set()
    for pair in pairs:
        payload, differences = frozen_run['session'].load_pair(pair)
        assert payload['draw_count'] == len(differences) == frozen_run['controls'].bootstrap_replicates
        refs.add(payload['draws_ref'])
        assert payload['draws_matrix_shared'] is True
    assert len(refs) == 1


@pytest.mark.time_limit(180)
def test_saved_draws_equal_an_independent_frozen_bootstrap(frozen_run):
    """Rebuild ID draws from the checkpoint and compare to a fresh frozen call."""
    from fp_persistence.bootstrap import paired_entity_bootstrap_difference
    from fp_persistence.persistence import compute_persistence_summary
    session = frozen_run['session']
    pair = _pairs(frozen_run)[0]
    left_key, right_key = pair.split('__VS__')
    left = runner.restore_frame(session.load(session.model_path(left_key))['entity_frame'])
    right = runner.restore_frame(session.load(session.model_path(right_key))['entity_frame'])
    fresh = paired_entity_bootstrap_difference(
        left, right, entity_column='CUSTOMER_ID',
        statistic=lambda f: compute_persistence_summary(f).proportion * 100,
        replicates=frozen_run['controls'].bootstrap_replicates, rng_seed=frozen_run['controls'].bootstrap_seed,
        ci_level=0.90)
    payload, differences = session.load_pair(pair)
    assert session.load_pair_draws(pair) == fresh.draws
    assert [x.hex() for x in differences.tolist()] == [float(x).hex() for x in fresh.differences]
    assert [float(x).hex() for x in payload['interval']] == [float(x).hex() for x in fresh.interval]


@pytest.mark.time_limit(180)
def test_resume_replays_everything_exactly(frozen_run, tmp_path):
    copy = tmp_path / 'copy'
    shutil.copytree(frozen_run['folder'], copy)
    session = runner.CheckpointSession(copy, frozen_run['identity'], kernel_mode='frozen')
    from stage21_synthetic_fixture import synthetic_frame
    replayed = json.loads(runner.json_bytes(runner.run_with_checkpoints(
        synthetic_frame(), frozen_run['manifest'], frozen_run['controls'], session)))
    assert session.new_models == 0 and session.new_pairs == 0
    assert deep_differences(frozen_run['results'], replayed) == []


def _copy(frozen_run, tmp_path):
    copy = tmp_path / 'tamper'
    shutil.copytree(frozen_run['folder'], copy)
    return copy, runner.CheckpointSession(copy, frozen_run['identity'], kernel_mode='frozen')


def test_tampered_differences_fail_closed(frozen_run, tmp_path):
    copy, session = _copy(frozen_run, tmp_path)
    pair = _pairs(frozen_run)[3]
    npz = session.pair_paths(pair)[1]
    blob = bytearray(npz.read_bytes()); blob[len(blob) // 2] ^= 0xFF; npz.write_bytes(bytes(blob))
    with pytest.raises(RuntimeError, match='corrupted'):
        session.load_pair(pair)
    assert runner.verify_checkpoint_tree(copy)['errors']


def test_truncated_draw_matrix_fails_closed(frozen_run, tmp_path):
    copy, session = _copy(frozen_run, tmp_path)
    matrix = next(session.draws_dir.glob('*.npz'))
    matrix.write_bytes(matrix.read_bytes()[:50])
    with pytest.raises(RuntimeError):
        session.load_pair(_pairs(frozen_run)[0])


def test_tampered_envelope_fails_closed(frozen_run, tmp_path):
    copy, session = _copy(frozen_run, tmp_path)
    envelope = session.pair_paths(_pairs(frozen_run)[1])[0]
    data = json.loads(envelope.read_text())
    data['payload']['interval'][0] -= 1e-9
    envelope.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match='INTEGRITY'):
        session.load_pair(_pairs(frozen_run)[1])


def test_identity_change_blocks_checkpoint_use(frozen_run, tmp_path):
    copy, _ = _copy(frozen_run, tmp_path)
    changed = dict(frozen_run['identity'], kernel_mode='accelerated')
    session = runner.CheckpointSession(copy, changed, kernel_mode='accelerated')
    with pytest.raises(RuntimeError, match='provenance mismatch'):
        session.load_pair(_pairs(frozen_run)[0])


def test_incomplete_temp_files_are_reported_not_trusted(frozen_run, tmp_path):
    copy, session = _copy(frozen_run, tmp_path)
    (session.pair_dir / 'x.json.incomplete-123').write_text('{partial')
    report = runner.verify_checkpoint_tree(copy)
    assert report['errors'] == []
    assert report['incomplete_temp_files'] == ['checkpoints/rq2_pairs/x.json.incomplete-123']


def test_alert_digests_distinguish_order_from_membership():
    a = runner.alert_digests((3, 1, 2))
    b = runner.alert_digests((1, 2, 3))
    assert a['membership_alert_sha256'] == b['membership_alert_sha256']
    assert a['ordered_alert_sha256'] != b['ordered_alert_sha256']


def test_entity_type_roundtrip_is_exact():
    entities = np.empty(4, dtype=object)
    entities[:] = [1, np.int64(2), 'C3', 4]
    decoded = runner.decode_entities(runner.encode_entities(entities))
    assert [type(x) for x in decoded] == [type(x) for x in entities]
    assert decoded.tolist() == entities.tolist()
